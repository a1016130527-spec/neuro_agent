import numpy as np
import nibabel as nib
from nilearn.input_data import NiftiLabelsMasker
from nilearn import datasets
from nilearn.image import resample_to_img
from nilearn.connectome import ConnectivityMeasure
import bct  # 必须安装 bctpy
import os
from app.config import AAL_ANNOTATIONS_ZH, SCHAEFER_100_7NET_ANNOTATIONS
from scipy.stats import zscore
from scipy.spatial.distance import pdist, squareform

class NeuroToolbox:
    def __init__(self):
        self.trace_log = []
        # 预加载标准 MNI 模板 (2mm)，作为所有数据的标准空间
        self.mni_template = datasets.load_mni152_template()
        aal = datasets.fetch_atlas_aal()
        self.aal_img = nib.load(aal.maps)
        self.aal_labels = [
            l.decode("utf-8") if isinstance(l, bytes) else str(l)
            for l in aal.labels
        ]
        # atlas.indices 是字符串列表，比如 ["7101", "7102", ...]
        self.aal_indices = [int(i) for i in aal.indices]

        # 直接建一个「数值 code → 文本 label」的字典
        self.aal_code_to_label = {
            int(code): label
            for code, label in zip(self.aal_indices, self.aal_labels)
        }
        self.aal_desc = "AAL (Anatomical)"

    def _log(self, step, msg, meta=None, result=None):
        """
        如果连续两次是同一个 step，则合并到同一条记录里，避免时间线出现多个重复卡片。
        额外支持：
        - meta: 结构化信息，evaluator 用
        - result: 本步主结果，可选
        """
        if self.trace_log and self.trace_log[-1].get("step") == step:
            entry = self.trace_log[-1]
            entry["details"] += "\n" + msg
        else:
            entry = {"step": step, "details": msg}
            self.trace_log.append(entry)

        # 合并 meta
        if meta:
            old_meta = entry.get("meta") or {}
            old_meta.update(meta)
            entry["meta"] = old_meta

        # 记录主结果
        if result is not None:
            entry["result"] = result

        print(f"✅ [{step}] {msg}")

    def aal_find_lr_ids(self, roi_name: str):
        """
        给定 roi_name（如 Hippocampus），返回 AAL 图谱里对应的左/右 ROI code。
        返回: (left_id, right_id, left_label, right_label)
        """
        if not roi_name:
            raise ValueError("aal_find_lr_ids: roi_name is empty")

        name = str(roi_name).strip().lower()
        if "海马" in name:
            name = "hippocampus"

        left = right = None
        left_label = right_label = None

        for code, label in (self.aal_code_to_label or {}).items():
            lab = str(label)
            low = lab.lower()
            if name in low:
                if low.endswith("_l") or low.endswith(" left"):
                    left = int(code)
                    left_label = lab
                elif low.endswith("_r") or low.endswith(" right"):
                    right = int(code)
                    right_label = lab

        if left is None or right is None:
            raise ValueError(
                f"aal_find_lr_ids: cannot find L/R for roi='{roi_name}'. "
                f"found_left={left}, found_right={right}"
            )

        return left, right, left_label, right_label

    def build_aal_roi_mask_nifti(self, roi_ids, output_path: str):
        """
        根据 AAL maps 生成 ROI mask（值=1，其它=0），并重采样到 mni_template 空间。
        roi_ids: list[int]，例如 [left_id, right_id]
        """
        import numpy as np
        import os
        import nibabel as nib
        from nilearn.image import resample_to_img

        if not roi_ids:
            raise ValueError("build_aal_roi_mask_nifti: roi_ids is empty")

        roi_ids = [int(x) for x in roi_ids]

        atlas_rs = resample_to_img(self.aal_img, self.mni_template, interpolation="nearest")
        atlas_data = np.squeeze(atlas_rs.get_fdata()).astype(int)

        mask = np.isin(atlas_data, roi_ids).astype(np.float32)
        out_img = nib.Nifti1Image(mask, atlas_rs.affine, atlas_rs.header)

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        out_img.to_filename(output_path)
        return output_path


     # ================= 0. Inspector: 数据侦探 =================
    def inspect_data(self, file_path):
        """
        [预处理工具]
        在 Planner 介入之前运行。返回文件的物理属性。
        如果 file_path 为 None，返回空状态。
        """
        info = {
            "has_file": False,      # 核心标志位
            "path": None,
            "is_matrix": False,
            "is_nifti": False,
            "ndim": 0,
            "shape": (),
            "recommendation": "no_data_qa" # 默认推荐：纯问答
        }

        if not file_path or not os.path.exists(file_path):
            return info
        
        info["has_file"] = True
        info["path"] = file_path

        try:
            # 1. 检查是否是纯文本/矩阵文件
            if str(file_path).endswith(('.csv', '.txt', '.npy', '.mat')):
                info["is_matrix"] = True
                info["recommendation"] = "branch_matrix"
                return info

            # 2. 检查 NIfTI
            img = nib.load(file_path)
            data_shape = img.shape
            
            info["is_nifti"] = True
            info["shape"] = data_shape
            info["ndim"] = len(data_shape)

            if len(data_shape) == 4 and data_shape[3] > 1:
                info["recommendation"] = "branch_fmri" 
            else:
                # 3D 或 4D单帧 -> 静态图
                info["recommendation"] = "branch_static_map"

        except Exception as e:
            print(f"❌ Inspect Error: {e}")
            info["error"] = str(e)
            info["recommendation"] = "error_file"
        
        if info["has_file"]:
            self._log("inspect_data", f"File check passed. Shape: {info['shape']}. Recommendation: {info['recommendation']}")
            
        return info

    def preprocess_standardize_space(self, source_file, output_path=None, **kwargs):
        """
        将脑图重采样到 MNI 空间。
        
        参数:
          source_file: 输入文件路径
          output_path: (可选) 显式指定保存结果的路径。
                       如果 Planner 传了 'temp_mni.nii.gz'，就存为这个名字。
        """
        try:
            # 1. 加载
            img = nib.load(source_file)
            
            # 2. 处理
            resampled_img = resample_to_img(img, self.mni_template, interpolation='continuous')
            
            # 3. 决定保存路径
            if output_path:
                # 如果 Planner 指定了路径，直接使用
                # 防御：确保目录存在
                save_dir = os.path.dirname(output_path)
                if save_dir and not os.path.exists(save_dir):
                    os.makedirs(save_dir)
                
                final_save_path = output_path
            else:
                # 备用逻辑：如果没有指定，自动生成后缀
                dir_name = os.path.dirname(source_file)
                base_name = os.path.basename(source_file).split('.nii')[0]
                final_save_path = os.path.join(dir_name, f"{base_name}_mni.nii.gz")
            
            # 4. 存盘
            resampled_img.to_filename(final_save_path)
            
            self._log("preprocessing", f"Resampled and SAVED to: {final_save_path}")
            
            # 5. 返回路径字符串
            return final_save_path

        except Exception as e:
            raise RuntimeError(f"Preprocessing failed: {str(e)}")
        
 # ================= 2. Parcellation: 脑区提取 (File Out) =================
    def parcellate_and_extract(self, source_file, atlas_name, output_path=None, **kwargs):
        """
        [File In -> File Out]
        根据图谱提取信号，并将结果保存为 JSON 文件。
        
        参数:
          source_file: 预处理后的 NIfTI 文件路径
          atlas_name: 图谱名称 ('aal' 或 'schaefer')
          output_path: (Planner 必须指定) 提取结果的保存路径，建议以 .json 结尾
        """
        import json
        import numpy as np
        
        # 1. 路径防御
        if not source_file or not os.path.exists(source_file):
             raise ValueError(f"parcellate_and_extract: Source file not found: {source_file}")

        # 如果 Planner 没指定输出路径（虽然约定了会指定），给一个默认值防止崩溃
        if not output_path:
            dir_name = os.path.dirname(source_file)
            base_name = os.path.basename(source_file).split('.')[0]
            output_path = os.path.join(dir_name, f"{base_name}_roi_data.json")

        try:
            # 2. 准备图谱
            atlas_name_l = atlas_name.lower()
            if atlas_name_l == "aal":
                atlas_img = self.aal_img
                labels = self.aal_labels
                desc = self.aal_desc
            elif "schaefer" in atlas_name_l:
                dataset = datasets.fetch_atlas_schaefer_2018(n_rois=100)
                atlas_img = nib.load(dataset.maps)
                labels = [
                    l.decode("utf-8") if isinstance(l, bytes) else str(l)
                    for l in dataset.labels
                ]
                desc = "Schaefer 2018 (Functional)"
            else:
                # 默认 fallback
                dataset = datasets.fetch_atlas_schaefer_2018(n_rois=100)
                atlas_img = nib.load(dataset.maps)
                labels = dataset.labels
                desc = "Schaefer (Default)"

            # 3. 提取数据 (Nilearn)
            masker = NiftiLabelsMasker(
                labels_img=atlas_img,
                standardize=False, 
                resample_to_img=self.mni_template,
                verbose=0
            )
            
            # fit_transform 返回的是 numpy array
            data_extracted = masker.fit_transform(source_file) # shape: (1, n_rois)
            
            # 4. 数据清洗与序列化准备
            # JSON 不支持 numpy 类型，必须转为 Python list 和 float
            clean_values = data_extracted[0].tolist() 
            
            clean_labels = []
            for l in labels:
                if isinstance(l, bytes):
                    clean_labels.append(l.decode('utf-8'))
                else:
                    clean_labels.append(str(l))

            # 5. 构造要保存的数据包
            data_package = {
                "description": f"Extracted using {desc}",
                "atlas_name": atlas_name, # 用于下一步验证
                "values": clean_values,
                "labels": clean_labels,
                "source_nifti": source_file
            }
            
            # 6. 写入文件 (File Out)
            # 确保目录存在
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data_package, f, indent=4, ensure_ascii=False)
            
            self._log(
                        "parcellation",
                        f"Atlas: {atlas_name} ({desc}) | Extracted {len(clean_labels)} ROIs. Saved to: {output_path}"
                    )
            # 🔥 严格返回文件路径，供下一步使用
            return output_path

        except Exception as e:
            raise RuntimeError(f"Parcellation failed: {str(e)}")
    # ================= 3. Matrix Construction: 构建矩阵 =================
    def build_connectivity_matrix(self, extracted_data, method="correlation"):
        """
        对应流程中的: Functional Matrix Construction
        只有输入是时间序列 (T > 1) 时才能调用此函数。
        """
        # 检查维度：fMRI 提取后通常是 (Time_Points, Num_Regions)
        if extracted_data.ndim != 2:
             raise ValueError("Input data is not 2D time-series.")
        
        # 如果第一维太小 (比如只有1)，说明不是时间序列
        if extracted_data.shape[0] < 5:
             raise ValueError(f"Time dimension too short ({extracted_data.shape[0]}). Cannot calculate correlation.")

        measure = ConnectivityMeasure(kind=method)
        matrix = measure.fit_transform([extracted_data])[0]
        np.fill_diagonal(matrix, 0)
        
        self._log("matrix_construction", f"Built {method} matrix. Shape: {matrix.shape}")
        return matrix
    
    def build_static_connectivity_matrix(
        self,
        source_file,
        method: str = "morphological_similarity",
        zscore_values: bool = True,
        **kwargs
    ):
        """
        从 parcellate_and_extract 输出的 ROI JSON 构造“静态形态学相似性网络”。

        节点：每个 ROI
        边权重：基于 ROI 数值差异的相似度（自定义，但用 SciPy 做底层计算）
        """
        import json
        import numpy as np
        import os

        if not source_file or not os.path.exists(source_file):
            raise ValueError(
                f"build_static_connectivity_matrix: ROI json not found: {source_file}"
            )

        with open(source_file, "r", encoding="utf-8") as f:
            roi_data = json.load(f)

        if "values" not in roi_data:
            raise ValueError(
                "build_static_connectivity_matrix: ROI JSON 中缺少 'values' 字段"
            )

        values = np.asarray(roi_data["values"], dtype=float)
        if values.ndim > 1:
            values = values.reshape(-1)

        # z-score 交给 SciPy
        if zscore_values:
            v = zscore(values, ddof=1)
        else:
            v = values.astype(float)

        # 用 SciPy 计算 pairwise 距离（这里用 L1，方便解释为“差异”）
        # v.shape -> (n_rois,)，先reshape为 (n_rois, 1)，再用 pdist
        dist_vec = pdist(v.reshape(-1, 1), metric="cityblock")
        diff = squareform(dist_vec)  # (n_rois, n_rois)

        max_diff = float(diff.max())
        if max_diff == 0:
            # 说明所有 ROI 完全一样，这种情况下网络没有判别信息
            sim = np.zeros_like(diff)
        else:
            sim = 1.0 - diff / max_diff

        np.fill_diagonal(sim, 0.0)

        self._log(
            "build_static_connectivity_matrix",
            f"Built static morphometric matrix from {os.path.basename(source_file)}. "
            f"Shape: {sim.shape}",
            meta={"analysis_type": "static_morphometric_network"},
            result={"shape": sim.shape},
        )

        return sim

    # =========================================================
    # 修复点 1: 恢复 Planner 习惯调用的函数名
    # =========================================================
    def load_connectivity_matrix(self, file=None, data=None, **kwargs):
        """
        加载连接矩阵。兼容 file/data 参数。
        """
        # 兼容 executer 可能传来的不同参数名
        file_path = file or data or kwargs.get('source_file')
        
        if not file_path:
            raise ValueError("load_connectivity_matrix: 未提供文件路径")

        try:
            # 如果已经是 numpy 数组，直接返回
            if isinstance(file_path, np.ndarray):
                return file_path

            if str(file_path).endswith('.nii') or str(file_path).endswith('.nii.gz'):
                img = nib.load(file_path)
                matrix = img.get_fdata()
                # 压缩多余维度 (e.g., 1x200x200 -> 200x200)
                matrix = np.squeeze(matrix)
                
                self._log("load_connectivity_matrix", f"Loaded Nifti from {os.path.basename(file_path)}, shape: {matrix.shape}")
                return matrix
            elif str(file_path).endswith(('.txt', '.csv')):
                matrix = np.loadtxt(file_path)
                self._log("load_connectivity_matrix", f"Loaded Text from {os.path.basename(file_path)}")
                return matrix
            else:
                # 尝试当作 Nifti 加载
                img = nib.load(file_path)
                return np.squeeze(img.get_fdata())
        except Exception as e:
            raise ValueError(f"无法加载文件 {file_path}: {str(e)}")

    # =========================================================
    # 修复点 2: 恢复 threshold_matrix 独立函数
    # =========================================================
    def threshold_matrix(self, matrix, threshold=0.2, **kwargs):
        """
        对矩阵进行阈值处理。
        """
        if matrix is None:
            raise ValueError("threshold_matrix: 输入矩阵为空 (None)")
        
        # 防御性检查：如果上一步失败传进来的是文件名字符串
        if isinstance(matrix, str):
             raise ValueError(f"threshold_matrix 接收到了字符串 '{matrix}' 而不是矩阵。请检查上一步 load_connectivity_matrix 是否成功。")

        try:
            arr = np.array(matrix)
            # 简单的绝对值阈值
            arr[np.abs(arr) < float(threshold)] = 0
            self._log("threshold_matrix", f"Applied threshold {threshold}. Non-zero edges: {np.count_nonzero(arr)}")
            return arr
        except Exception as e:
             raise RuntimeError(f"阈值处理失败: {str(e)}")

    # =========================================================
    # 修复点 3: 这里的输入检查和严谨计算逻辑
    # =========================================================
    def compute_graph_metrics(self, matrix, threshold=None, **kwargs):
        """
        计算图论指标。严格使用 bctpy。
        """
        # 1. 关键防御：检查 matrix 类型
        if matrix is None:
             raise ValueError("compute_graph_metrics: 输入矩阵为空")
        
        if isinstance(matrix, str):
            # 尝试最后一次自动加载（容错机制）
            print(f"⚠️ Warning: compute_graph_metrics received a string path '{matrix}'. Trying to auto-load...")
            try:
                matrix = self.load_connectivity_matrix(file=matrix)
            except:
                raise ValueError(f"CRITICAL: compute_graph_metrics 接收到的是文件名 '{matrix}' 而不是矩阵数据，且自动加载失败。请检查 Pipeline 顺序。")

        try:
            # 确保是 Numpy 数组
            adj = np.array(matrix, dtype=float)
            
            # 如果在这个函数里也传了 threshold，再次过滤
            if threshold is not None:
                adj[np.abs(adj) < float(threshold)] = 0
            
            results = {}
            
            # --- 严谨计算开始 (BCT) ---
            
            # 聚类系数
            C_local = bct.clustering_coef_wu(adj)
            results['clustering_coefficient'] = float(np.mean(C_local))
            
            # 特征路径长度
            # 距离矩阵：倒数 (忽略0值和无穷大)
            with np.errstate(divide='ignore'):
                inv_adj = 1.0 / adj
            inv_adj[np.isinf(inv_adj)] = 0
            
            mapping = bct.distance_wei(inv_adj)
            dist_matrix = mapping[0]
            results['characteristic_path_length'] = float(bct.charpath(dist_matrix)[0])
            
            # --- 小世界属性 (Sigma) ---
            # 显式记录隐式操作，供 Evaluator 抓取
            self._log("compute_graph_metrics", "flag:implicit_randomization | Generated 5 random null models via bct.randmio_und_connected for Sigma calculation.")
            
            # 生成随机网络 (保持度分布)
            rand_adj, _ = bct.randmio_und_connected(adj.copy(), 5)
            
            C_rand = np.mean(bct.clustering_coef_wu(rand_adj))
            
            # 随机网络的路径长度
            with np.errstate(divide='ignore'):
                inv_rand = 1.0 / rand_adj
            inv_rand[np.isinf(inv_rand)] = 0
            dist_rand = bct.distance_wei(inv_rand)[0]
            L_rand = bct.charpath(dist_rand)[0]
            
            gamma = results['clustering_coefficient'] / C_rand if C_rand > 0 else 0
            lam = results['characteristic_path_length'] / L_rand if L_rand > 0 else 0
            results['sigma_small_worldness'] = gamma / lam if lam > 0 else 0

            self._log("compute_graph_metrics", f"Computed via bctpy. Sigma: {results['sigma_small_worldness']:.2f}")
            return results

        except NameError:
             raise RuntimeError("未安装 bctpy 库 (pip install bctpy)")
        except Exception as e:
             raise RuntimeError(f"BCT 图论计算失败: {str(e)}")

    # 保留 parcellation 以备不时之需
    def parcellate_brain(self, source_file, **kwargs):
        # ... (可以使用之前的 parcellate_brain 代码) ...
        pass
    def generate_report(self, data=None, **kwargs):
        """
        生成简单的分析总结报告
        """
        msg = "Report Generated."
        if data is not None:
            # 如果是 numpy 数组
            if hasattr(data, 'shape'):
                msg += f" Processed data shape: {data.shape}."
                # 如果是 1D 数据（静态图提取结果），可以输出一些统计值
                if len(data.shape) == 2 and data.shape[0] == 1:
                    max_val = np.max(data)
                    min_val = np.min(data)
                    msg += f" Max activation: {max_val:.4f}, Min: {min_val:.4f}"
            
        self._log("generate_report", msg)
        # 返回一个简单的字典作为结果
        return {"report_summary": msg, "data_preview": str(data) if data is not None else "No Data"}

    # ================= 4. Analysis: 侧化指数计算 =================
  # ================= 4. Analysis: 侧化指数计算 (File In) =================
        # ================= 4. Analysis: 侧化指数计算 (File In) =================
    def calculate_lateralization(self, source_file=None, roi_name=None, output_path=None, **kwargs):
        """
        [File In -> File Out]
        读取 ROI 数据文件 (.json)，计算侧化指数。

        参数:
          source_file: （兼容参数）可能是 JSON，也可能是被 executer 自动注入的 NIfTI
          roi_name: 目标脑区 (如 'Hippocampus')
          output_path: (可选) 结果保存路径
          
        兼容 Planner 不同的参数命名方式：
          - roi_data
          - roi_json
          - data
          - file
          - source_file
        """
        import json
        import numpy as np
        import os

        # -------- 1. 收集所有可能的文件路径候选 --------
        candidates = []

        # 显式传入的 source_file 也作为候选之一
        if source_file:
            candidates.append(source_file)

        # Planner 可能用的其他名字
        for key in ['roi_data', 'roi_json', 'data', 'file']:
            v = kwargs.get(key)
            if v:
                candidates.append(v)

        # 去重
        candidates = list(dict.fromkeys(candidates))

        if not candidates:
            raise ValueError("calculate_lateralization: 没有收到任何 ROI 数据文件路径（source_file / roi_data / roi_json / data / file 都为空）。")

        # -------- 2. 优先选取存在的 JSON 文件 --------
        roi_path = None

        for p in candidates:
            if isinstance(p, str) and p.lower().endswith('.json') and os.path.exists(p):
                roi_path = p
                break

        # 如果没有找到 JSON，但有存在的非 JSON 文件，给出更明确的错误提示
        if roi_path is None:
            existing = [p for p in candidates if isinstance(p, str) and os.path.exists(p)]
            if existing:
                raise ValueError(
                    "calculate_lateralization: 找到的文件都不是 .json，无法作为 ROI 数据读取。\n"
                    f"候选路径: {existing}\n"
                    "请确认 parcellate_and_extract 的输出路径是否正确传给了 calculate_lateralization。"
                )
            else:
                raise ValueError(
                    "calculate_lateralization: 提供的候选路径均不存在，请检查 temp_data 目录和 Planner 的参数传递。"
                )

        # -------- 3. 正式读取 ROI JSON --------
        self._log("lateralization", f"Loading ROI data from file: {roi_path}")

        try:
            with open(roi_path, 'r', encoding='utf-8') as f:
                roi_data = json.load(f)
        except Exception as e:
            raise ValueError(f"Failed to load JSON file {roi_path}: {e}")

        # -------- 4. 数据完整性检查 --------
        if "values" not in roi_data or "labels" not in roi_data:
            raise ValueError("Invalid JSON format. Expected keys 'values' and 'labels'.")

        values = roi_data["values"]
        labels = roi_data["labels"]
        atlas_used = roi_data.get("atlas_name", "Unknown")

        if roi_name is None:
            raise ValueError("calculate_lateralization: roi_name 不能为空。")

        # -------- 5. 核心计算逻辑 --------
        target_l = f"{roi_name}_L".lower()
        target_r = f"{roi_name}_R".lower()
        idx_l, idx_r = -1, -1

        for i, label_str in enumerate(labels):
            label_lower = str(label_str).lower()
            if target_l in label_lower:
                idx_l = i
            elif target_r in label_lower:
                idx_r = i

        if idx_l == -1 or idx_r == -1:
            raise ValueError(f"ROI '{roi_name}' (L/R) not found in atlas '{atlas_used}'.")

        val_l = values[idx_l]
        val_r = values[idx_r]

        numerator = np.subtract(val_l, val_r)
        denominator = np.add(val_l, val_r)

        li = 0.0
        if not np.isclose(denominator, 0):
            li = float(numerator / denominator)

        # -------- 6. 结果构造 & 输出 --------
        result = {
            "target_roi": roi_name,
            "data_source": roi_path,
            "lateralization_index": li,
            "left_value": val_l,
            "right_value": val_r,
            "interpretation": "Left Dominant" if li > 0.2 else ("Right Dominant" if li < -0.2 else "Symmetric")
        }

        # ✅ 通用标记：这个结果适合作为“主结果”，Executer 会识别这个标记
        result["_primary"] = True

        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=4)
            self._log("lateralization", f"LI calculated: {li:.3f}. Result saved to {output_path}")
        else:
            self._log("lateralization", f"LI calculated: {li:.3f} ({result['interpretation']})")

        return result
    
    def auto_annotate_static_map(
            self,
            source_file,
            atlas_name="aal",
            threshold=None,
            top_k=10,
            output_path=None,
            annotation_dict_path=None,
            lang="zh",
            **kwargs
        ):
        import os
        import json
        import numpy as np
        import nibabel as nib
        from nilearn import datasets
        from nilearn.image import resample_to_img

        if not source_file or not os.path.exists(source_file):
            raise ValueError(f"auto_annotate_static_map: source_file not found: {source_file}")

        img = nib.load(source_file)
        data = np.squeeze(img.get_fdata())
        if data.ndim != 3:
            raise ValueError(f"auto_annotate_static_map expects 3D map, got shape {data.shape}")

        atlas_name_l = atlas_name.lower()

        # ---------- 0) 自动选择 + 加载注释字典 + 调试输出 ----------

        if annotation_dict_path is None:
            if atlas_name_l == "aal":
                annotation_dict_path = str(AAL_ANNOTATIONS_ZH)
            elif "schaefer" in atlas_name_l:
                annotation_dict_path = str(SCHAEFER_100_7NET_ANNOTATIONS)

        annotation_dict = None
        if annotation_dict_path:
            print(f"[DEBUG] atlas={atlas_name_l}, annotation_dict_path={annotation_dict_path}, exists={os.path.exists(annotation_dict_path)}")
        if annotation_dict_path and os.path.exists(annotation_dict_path):
            try:
                with open(annotation_dict_path, "r", encoding="utf-8") as f:
                    annotation_dict = json.load(f)
                print(f"[DEBUG] loaded annotation_dict type={type(annotation_dict)}, len={len(annotation_dict) if hasattr(annotation_dict,'__len__') else 'NA'}")
                
                # 如果是 list（常见 JSON 结构），自动转成 dict[label] -> entry
                if isinstance(annotation_dict, list):
                    tmp = {}
                    for item in annotation_dict:
                        if isinstance(item, dict):
                            key = item.get("label") or item.get("name") or item.get("id")
                            if key is not None:
                                tmp[str(key)] = item
                    annotation_dict = tmp
                    print(f"[DEBUG] annotation_dict converted from list to dict, len={len(annotation_dict)}")

                # 打印少量 key 做 sanity check
                sample_keys = list(annotation_dict.keys())[:5]
                print("[DEBUG] annotation_dict sample keys:", sample_keys)
                for k in sample_keys:
                    print("[DEBUG] sample entry for", k, "=", annotation_dict[k])
            except Exception as e:
                print(f"⚠️ [auto_annotate_static_map] Failed to load annotation_dict: {e}")
                annotation_dict = None
        else:
            print("[DEBUG] annotation_dict_path not set or file not found, annotations will be None")

        # ---------- 1) 选择 atlas ----------

        if atlas_name_l == "aal":
            atlas_img = self.aal_img
            labels = self.aal_labels
            code_to_label = self.aal_code_to_label
            desc = self.aal_desc
        elif "schaefer" in atlas_name_l:
            dataset = datasets.fetch_atlas_schaefer_2018(n_rois=100)
            atlas_img = nib.load(dataset.maps)
            labels = [
                l.decode("utf-8") if isinstance(l, bytes) else str(l)
                for l in dataset.labels
            ]
            code_to_label = None
            desc = "Schaefer 2018 (Functional)"
        elif "harvard" in atlas_name_l or "oxford" in atlas_name_l:
            dataset = datasets.fetch_atlas_harvard_oxford("cort-maxprob-thr25-2mm")
            atlas_img = nib.load(dataset.maps)
            labels = [
                l.decode("utf-8") if isinstance(l, bytes) else str(l)
                for l in dataset.labels
            ]
            code_to_label = None
            desc = "Harvard-Oxford"
        else:
            dataset = datasets.fetch_atlas_aal()
            atlas_img = nib.load(dataset.maps)
            labels = [
                l.decode("utf-8") if isinstance(l, bytes) else str(l)
                for l in dataset.labels
            ]
            code_to_label = None
            desc = "AAL (Default)"

        # ---------- 2) resample atlas 到 data 空间 ----------
        atlas_rs = resample_to_img(atlas_img, img, interpolation="nearest")
        atlas_data = np.squeeze(atlas_rs.get_fdata()).astype(int)

        # ---------- 3) 阈值掩模 ----------
        if threshold is not None:
            mask = np.abs(data) > float(threshold)
        else:
            mask = np.ones_like(data, dtype=bool)

        # ---------- 4) ROI 统计 ----------
        roi_scores = []
        roi_ids = np.unique(atlas_data)
        roi_ids = roi_ids[roi_ids != 0]

        # 小工具：解析 label + 判别半球
        def _parse_label(label_str: str):
            """
            统一处理几种常见命名：
            - AAL:       Frontal_Sup_L / Frontal_Sup_R
            - Schaefer: 7Networks_LH_SalVentAttn_Med_1
            - 其他：      ..._Left / ..._Right 等
            """
            s = str(label_str).strip()
            if not s:
                return s, "Unknown"

            s_std = s.replace("-", "_")
            tokens = [t for t in s_std.split("_") if t]
            lower_tokens = [t.lower() for t in tokens]

            hemi = "Unknown"
            base_tokens = tokens

            # 情况 1：最后一个 token 是 L / R / LH / RH / Left / Right（AAL 常见）
            if lower_tokens[-1] in ("l", "lh", "left"):
                hemi = "Left"
                base_tokens = tokens[:-1]
            elif lower_tokens[-1] in ("r", "rh", "right"):
                hemi = "Right"
                base_tokens = tokens[:-1]
            else:
                # 情况 2：像 Schaefer 一样，某个中间 token 是 LH / RH
                if "lh" in lower_tokens:
                    hemi = "Left"
                elif "rh" in lower_tokens:
                    hemi = "Right"
                # Schaefer 不要把末尾数字去掉，所以 base_tokens 不动

            base = "_".join(base_tokens).strip(" _-")
            if not base:
                base = s

            return base, hemi

        # 调试 AAL 编码情况
        if atlas_name_l == "aal":
            print("DEBUG AAL unique values (min, max):", int(roi_ids.min()), int(roi_ids.max()))
            print("DEBUG labels[1:5]:", labels[1:5])

        debug_counter = 0

        for rid in roi_ids:
            roi_mask = (atlas_data == rid) & mask
            if not np.any(roi_mask):
                continue

            vals = data[roi_mask]
            mean_val = float(np.mean(vals))
            peak_val = float(np.max(np.abs(vals)))
            voxel_frac = float(np.sum(roi_mask) / np.sum(atlas_data == rid))

            # AAL 用 code->label 映射；其他 atlas 直接用 labels 下标或回退
            if atlas_name_l == "aal" and code_to_label is not None:
                label = code_to_label.get(int(rid), f"ROI_{int(rid)}")
            else:
                if 0 <= int(rid) < len(labels):
                    label = labels[int(rid)]
                else:
                    label = f"ROI_{int(rid)}"

            base_label, hemisphere = _parse_label(label)

            # 功能注释（⭐ 这里是关键：更鲁棒的匹配逻辑）
            description = None
            if annotation_dict:
                entry = None

                # 1) 优先尝试 base_label（对 Schaefer, AAL 的“去尾缀名”情况）
                if base_label in annotation_dict:
                    entry = annotation_dict[base_label]
                # 2) 再尝试完整 label
                elif label in annotation_dict:
                    entry = annotation_dict[label]
                # 3) 再尝试 roi_id 作为 key（有些字典是 {"1": {...}}）
                elif str(int(rid)) in annotation_dict:
                    entry = annotation_dict[str(int(rid))]

                # 4) 从 entry 里取语言字段
                if entry is not None:
                    if isinstance(entry, dict):
                        description = (
                            entry.get(lang)
                            or entry.get("zh")
                            or entry.get("en")
                            or entry.get("desc")
                            or entry.get("description")
                        )
                    else:
                        description = str(entry)

            # 只打印少量 debug，别刷屏
            if debug_counter < 10:
                print(f"[DEBUG ROI] rid={rid}, label={label}, base_label={base_label}, hemi={hemisphere}, has_desc={description is not None}")
                debug_counter += 1

            roi_scores.append({
                "roi_id": int(rid),
                "label": label,
                "base_label": base_label,
                "hemisphere": hemisphere,
                "mean_value": mean_val,
                "peak_abs_value": peak_val,
                "activated_voxel_fraction": voxel_frac,
                "description": description,
            })

        # ---------- 5) 排序 & top_k ----------
        roi_scores.sort(key=lambda x: x["peak_abs_value"], reverse=True)
        if top_k is None:
            top_k_int = len(roi_scores)
        else:
            try:
                top_k_int = int(top_k)
                if top_k_int <= 0:
                    top_k_int = len(roi_scores)
            except (TypeError, ValueError):
                top_k_int = len(roi_scores)

        top_rois = roi_scores[:top_k_int]

        result = {
            "_primary": True,
            "analysis_type": "auto_atlas_annotation",
            "atlas_used": atlas_name,
            "atlas_desc": desc,
            "threshold": threshold,
            "top_k": top_k,
            "top_rois": top_rois,
            "source_nifti": source_file,
        }

        atlas_meta = {
            "analysis_type": "auto_atlas_annotation",
            "atlas": {
                "id": atlas_name_l,
                "display_name": desc,
                "roi_count": len(roi_ids),
            }
        }

        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)

            self._log(
                "auto_annotate_static_map",
                f"Annotated {len(top_rois)} ROIs using {desc}. Saved to {output_path}",
                meta=atlas_meta,
                result=result,
            )
        else:
            self._log(
                "auto_annotate_static_map",
                f"Annotated {len(top_rois)} ROIs using {desc}",
                meta=atlas_meta,
                result=result,
            )

        return result
  
# 全局实例
toolbox = NeuroToolbox()
