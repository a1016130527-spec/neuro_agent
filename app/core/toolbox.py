import numpy as np
import nibabel as nib
from nilearn.input_data import NiftiLabelsMasker
from nilearn import datasets
from nilearn.image import resample_to_img
from nilearn.connectome import ConnectivityMeasure
import bct  # 必须安装 bctpy
import os

class NeuroToolbox:
    def __init__(self):
        self.trace_log = []
        # 预加载标准 MNI 模板 (2mm)，作为所有数据的标准空间
        self.mni_template = datasets.load_mni152_template()

    def _log(self, step, msg):
        """
        如果连续两次是同一个 step，则合并到同一条记录里，避免时间线出现多个重复卡片。
        """
        if self.trace_log and self.trace_log[-1].get("step") == step:
            # 直接把新信息追加到同一条 details 里
            self.trace_log[-1]["details"] += "\n" + msg
        else:
            # 新的步骤，新增一条记录
            self.trace_log.append({"step": step, "details": msg})
        print(f"✅ [{step}] {msg}")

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
            if atlas_name.lower() == "aal":
                dataset = datasets.fetch_atlas_aal()
                atlas_filename = dataset.maps
                labels = dataset.labels 
                desc = "AAL (Anatomical)"
            elif "schaefer" in atlas_name.lower():
                dataset = datasets.fetch_atlas_schaefer_2018(n_rois=100)
                atlas_filename = dataset.maps
                labels = dataset.labels
                desc = "Schaefer 2018 (Functional)"
            else:
                # 默认 fallback
                dataset = datasets.fetch_atlas_schaefer_2018(n_rois=100)
                atlas_filename = dataset.maps
                labels = dataset.labels
                desc = "Schaefer (Default)"

            # 3. 提取数据 (Nilearn)
            masker = NiftiLabelsMasker(
                labels_img=atlas_filename, 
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
        annotation_dict_path=None,  # ⭐ 新增：可选的注释字典 JSON 路径
        lang="zh",                  # ⭐ 新增：优先使用哪种语言的描述
        **kwargs
    ):
        """
        [File In -> Dict/File Out]
        对静态脑图做自动图谱匹配与注释。
        输入必须是 MNI 空间的 3D/单帧 4D map。

        参数:
          source_file: NIfTI 静态图 (最好已 MNI)
          atlas_name: "aal" | "schaefer" | "harvard_oxford" 等
          threshold: (可选) 只统计 |value| > threshold 的体素
          top_k: 输出排名前 k 的 ROI
          output_path: (可选) 保存 JSON
          annotation_dict_path: (可选) 预生成的 label -> 描述 字典 JSON 路径
          lang: (可选) 'zh' / 'en' 等，用于从字典中选择语言
        """
        import os
        import json
        import numpy as np
        import nibabel as nib
        from nilearn import datasets
        from nilearn.image import resample_to_img

        if not source_file or not os.path.exists(source_file):
            raise ValueError(f"auto_annotate_static_map: source_file not found: {source_file}")

        img = nib.load(source_file)
        data = np.squeeze(img.get_fdata())  # 3D
        if data.ndim != 3:
            raise ValueError(f"auto_annotate_static_map expects 3D map, got shape {data.shape}")

        # ---------------- 0) 可选加载注释字典 ----------------
        # 形如：
        # {
        #   "Hippocampus": {
        #       "zh": "海马体，参与情景记忆和空间导航",
        #       "en": "Hippocampus, involved in memory formation and spatial navigation"
        #   },
        #   "Amygdala": { ... }
        # }
        annotation_dict = None
        if annotation_dict_path and os.path.exists(annotation_dict_path):
            try:
                with open(annotation_dict_path, "r", encoding="utf-8") as f:
                    annotation_dict = json.load(f)
            except Exception as e:
                print(f"⚠️ [auto_annotate_static_map] Failed to load annotation_dict: {e}")
                annotation_dict = None

        # ---------------- 1) fetch atlas ----------------
        atlas_name_l = atlas_name.lower()
        if atlas_name_l == "aal":
            atlas = datasets.fetch_atlas_aal()
            atlas_img = nib.load(atlas.maps)
            labels = atlas.labels
            desc = "AAL (Anatomical)"
        elif "schaefer" in atlas_name_l:
            atlas = datasets.fetch_atlas_schaefer_2018(n_rois=100)
            atlas_img = nib.load(atlas.maps)
            labels = atlas.labels
            desc = "Schaefer 2018 (Functional)"
        elif "harvard" in atlas_name_l or "oxford" in atlas_name_l:
            atlas = datasets.fetch_atlas_harvard_oxford('cort-maxprob-thr25-2mm')
            atlas_img = nib.load(atlas.maps)
            labels = atlas.labels
            desc = "Harvard-Oxford"
        else:
            # 默认 fallback
            atlas = datasets.fetch_atlas_aal()
            atlas_img = nib.load(atlas.maps)
            labels = atlas.labels
            desc = "AAL (Default)"

        # ---------------- 2) resample atlas to data space ----------------
        atlas_rs = resample_to_img(atlas_img, img, interpolation="nearest")
        atlas_data = np.squeeze(atlas_rs.get_fdata()).astype(int)

        # ---------------- 3) optional threshold mask ----------------
        if threshold is not None:
            mask = np.abs(data) > float(threshold)
        else:
            mask = np.ones_like(data, dtype=bool)

        # ---------------- 4) compute ROI stats ----------------
        roi_scores = []
        roi_ids = np.unique(atlas_data)
        roi_ids = roi_ids[roi_ids != 0]  # 0=background

        # 辅助函数：把 label 拆成 base_label + hemisphere，不针对某个 ROI 硬编码
        def _parse_label(label_str: str):
            s = str(label_str)
            base = s
            hemi = "Unknown"

            lower = s.lower().strip()
            if lower.endswith(("_l", "-l")) or lower.endswith(" left"):
                hemi = "Left"
            elif lower.endswith(("_r", "-r")) or lower.endswith(" right"):
                hemi = "Right"
            elif lower.endswith(("_lh", "-lh")):
                hemi = "Left"
            elif lower.endswith(("_rh", "-rh")):
                hemi = "Right"

            # 去掉常见半球后缀
            for token in [
                "_L", "_R", "-L", "-R",
                " left", " right",
                "_LH", "_RH", "-LH", "-RH",
                " Left", " Right",
            ]:
                if base.endswith(token):
                    base = base[:-len(token)]
                    base = base.strip(" _-")
                    break

            if not base:
                base = s
            return base, hemi

        for rid in roi_ids:
            roi_mask = (atlas_data == rid) & mask
            if not np.any(roi_mask):
                continue

            vals = data[roi_mask]
            mean_val = float(np.mean(vals))
            peak_val = float(np.max(np.abs(vals)))
            voxel_frac = float(np.sum(roi_mask) / np.sum(atlas_data == rid))

            label = labels[rid] if rid < len(labels) else f"ROI_{rid}"
            if isinstance(label, bytes):
                label = label.decode("utf-8")
            label = str(label)

            base_label, hemisphere = _parse_label(label)

            # -------- 尝试从注释字典里拿一段人话解释（如果有） --------
            description = None
            if annotation_dict and base_label in annotation_dict:
                entry = annotation_dict[base_label]
                if isinstance(entry, dict):
                    # 优先 lang，其次 zh，再其次 en
                    description = (
                        entry.get(lang)
                        or entry.get("zh")
                        or entry.get("en")
                    )
                else:
                    # entry 直接是字符串的情况
                    description = str(entry)

            roi_scores.append({
                "roi_id": int(rid),
                "label": label,
                "base_label": base_label,          # ✅ 结构化后的“脑区名”
                "hemisphere": hemisphere,          # ✅ 左/右/Unknown
                "mean_value": mean_val,
                "peak_abs_value": peak_val,
                "activated_voxel_fraction": voxel_frac,
                "description": description,        # ✅ 人话注释（可能为 None）
            })

        # ---------------- 5) sort by peak_abs_value ----------------
        roi_scores.sort(key=lambda x: x["peak_abs_value"], reverse=True)
        top_rois = roi_scores[:int(top_k)]

        result = {
            "_primary": True,  # ✅ 让 executer 注册为主结果
            "analysis_type": "auto_atlas_annotation",
            "atlas_used": atlas_name,
            "atlas_desc": desc,
            "threshold": threshold,
            "top_k": top_k,
            "top_rois": top_rois,
            "source_nifti": source_file
        }

        # ---------------- 6) optional save ----------------
        if output_path:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            self._log("auto_annotate_static_map", f"Annotation saved to {output_path}")
        else:
            self._log("auto_annotate_static_map", f"Annotated {len(top_rois)} ROIs using {desc}")

        return result

        
# 全局实例
toolbox = NeuroToolbox()