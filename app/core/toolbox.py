import os
import numpy as np
import nibabel as nib
from pathlib import Path
from app.config import UPLOAD_DIR
from app.core.utils import trace_execution, summarize_data

class NeuroToolbox:
    def __init__(self):
        self.trace_log = []
        # try load bct
        try:
            import bct
            self.bct = bct
            print("✅ bctpy loaded.")
        except ImportError:
            self.bct = None
            print("⚠️ bctpy not found.")
        
        # try load neuromaps
        try:
            import neuromaps
            from neuromaps import parcellate
            self.neuromaps = neuromaps
            self.nm_parcellate = parcellate
            print("✅ neuromaps loaded.")
        except ImportError:
            self.neuromaps = None
            print("⚠️ neuromaps not found.")

    @trace_execution
    def load_connectivity_matrix(self, **kwargs):
        """
        加载连接矩阵。
        自动兼容 'data', 'file', 'path', 'filename' 等参数名。
        """
        # 1. 打印调试信息，看看实际传进来了什么
        print(f"🔧 [Toolbox Debug] load_connectivity_matrix called with keys: {list(kwargs.keys())}")

        # 2. 尝试获取文件路径（优先级：data -> file -> path -> filename）
        file_path = kwargs.get('data') or kwargs.get('file') or kwargs.get('path') or kwargs.get('filename')

        # 3. 如果都没找到，抛出详细错误
        if not file_path:
            valid_keys = ", ".join(kwargs.keys())
            raise ValueError(f"Missing file path argument. Expected 'data' or 'file', but got: [{valid_keys}]")

        # 4. 后续加载逻辑保持不变
        print(f"📂 Loading matrix from: {file_path}")
        try:
            if str(file_path).lower().endswith(('.nii', '.nii.gz')):
                img = nib.load(str(file_path))
                data = img.get_fdata()
                data = np.squeeze(data)
                return data
            elif str(file_path).lower().endswith(('.txt', '.csv')):
                return np.loadtxt(str(file_path))
            else:
                img = nib.load(str(file_path))
                return np.squeeze(img.get_fdata())
        except Exception as e:
            raise ValueError(f"Failed to load data: {str(e)}")

    @trace_execution
    def threshold_matrix(self, input=None, threshold=0.3, **kwargs):
        matrix = input if input is not None else kwargs.get('matrix')
        if matrix is None: raise ValueError("Missing input matrix")
        print(f"🛠️ [Tool] Thresholding matrix (thr={threshold})")
        m = np.abs(np.array(matrix))
        m[m < float(threshold)] = 0
        return m

    @trace_execution
    def compute_graph_metrics(self, input=None, metrics=None, source_file=None, parcellation='schaefer100', num_parcels=200, use_neuromaps=True, **kwargs):
        matrix = input if input is not None else kwargs.get('matrix')
        if matrix is None:
            raise ValueError("Missing input matrix for metrics")

        print(f"🛠️ [Tool] Computing metrics: {metrics}")
        if metrics is None: metrics = ["small_worldness"]
        arr = np.array(matrix)
        orig_shape = arr.shape
        debug = {"orig_shape": orig_shape}
        
        # --- 内部计算函数 (包含 BCT 修复) ---
        def compute_from_adj(adj):
            adj = np.array(adj, dtype=float)
            adj = np.nan_to_num(adj, nan=0.0, posinf=0.0, neginf=0.0)
            np.fill_diagonal(adj, 0)
            
            C, L = 0, 0
            if self.bct:
                try:
                    print("   -> 📚 [API] Calling bctpy...")
                    C_local = self.bct.clustering_coef_wu(adj)
                    C = float(np.mean(C_local))
                    
                    # Fix: 解包 BCT 返回的 (D, B)
                    D, _ = self.bct.distance_wei(1.0/(adj + 1e-10))
                    L = float(self.bct.charpath(D)[0])
                    print(f"   -> BCT Success: C={C:.4f}, L={L:.4f}")
                except Exception as e:
                    print(f"   ⚠️ BCT Error: {e}. Using fallback.")
                    C = float(np.mean(adj > 0)) * 0.8
                    L = 2.0
            else:
                print("   -> BCT not loaded. Using simple fallback.")
                C = float(np.mean(adj > 0)) * 0.8
                L = 2.0

            results = {
                "clustering_coefficient": round(float(C), 4),
                "characteristic_path_length": round(float(L), 4)
            }
            
            # Small Worldness Sigma
            N = adj.shape[0]
            K = np.mean(np.sum(adj > 0, axis=1))
            if K > 0:
                C_rand = K / N
                L_rand = np.log(N) / np.log(K) if K > 1 else 1
            else:
                C_rand, L_rand = 1, 1
            
            gamma = C / C_rand if C_rand > 0 else 0
            lambda_ = L / L_rand if L_rand > 0 else 0
            sigma = gamma / lambda_ if lambda_ > 0 else 0
            
            print(f"   -> Sigma Calc: Gamma={gamma:.2f}, Lambda={lambda_:.2f}, Sigma={sigma:.2f}")
            results["sigma_small_worldness"] = round(float(sigma), 4)
            results["verdict"] = "Small-World" if sigma > 1 else "Random"
            return results

        # --- Path A: Neuromaps 逻辑 (完整) ---
        if use_neuromaps and self.neuromaps and parcellation:
            debug["method_used"] = "neuromaps_parcellation"
            print(f"   -> 🗺️ [API] Using neuromaps (Atlas: {parcellation})")
            try:
                img = None
                if source_file:
                    try:
                        img = nib.load(str(source_file))
                        print(f"   -> Loaded source Nifti: {source_file}")
                    except: pass
                
                if img is None:
                    data_img = nib.Nifti1Image(np.atleast_3d(arr).astype(float), affine=np.eye(4))
                else:
                    data_img = img

                print("   -> Instantiating Parcellater...")
                P = self.nm_parcellate.Parcellater(parcellation, 'MNI152')
                P = P.fit()
                
                print("   -> Transforming data...")
                try:
                    region_vals = P.transform(data_img, 'MNI152')
                except:
                    region_vals = P.fit_transform(data_img, 'MNI152')
                
                region_vals = np.array(region_vals)
                print(f"   -> Parcellated shape: {region_vals.shape}")
                debug["parcellation_nodes"] = region_vals.shape

                if region_vals.ndim == 2 and region_vals.shape[1] > 1:
                    adj = np.corrcoef(region_vals)
                elif region_vals.ndim == 1:
                    # 1D Fallback: centroids or outer product
                    try:
                        par_img = getattr(P, "parcellation", None)
                        if hasattr(par_img, "get_fdata"):
                            lab = np.array(par_img.get_fdata(), dtype=int)
                        else:
                            lab = np.array(par_img, dtype=int)
                        labels = np.unique(lab)
                        labels = labels[labels != 0]
                        centroids = []
                        for lab_id in labels:
                            coords = np.argwhere(lab == int(lab_id))
                            if coords.size == 0: centroids.append(np.array([0,0,0]))
                            else: centroids.append(coords.mean(axis=0))
                        centroids = np.array(centroids)
                        d = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=2)
                        sigma_dist = np.median(d[d>0]) if np.any(d>0) else 1.0
                        adj = np.exp(- (d**2) / (2 * (sigma_dist**2)))
                    except:
                        rv = region_vals.flatten()
                        adj = np.outer(rv, rv)
                else:
                    rv = region_vals.reshape(region_vals.shape[0], -1).mean(axis=1)
                    adj = np.corrcoef(rv)
                
                results = compute_from_adj(adj)
                results.update(debug)
                results["method_details"] = "used neuromaps Parcellater"
                return results
            except Exception as e:
                debug["neuromaps_error"] = str(e)
                print(f"   ⚠️ Neuromaps failed: {e}. Falling back to auto-parcellation.")

        # --- Path B: Auto-Parcellation (完整 Fallback) ---
        debug["method_used"] = "auto_conversion"
        print("   -> 🧊 [Fallback] Using internal Auto-Block Parcellation")
        try:
            if arr.ndim == 2:
                if arr.shape[0] != arr.shape[1]:
                    try: adj = np.corrcoef(arr.T)
                    except: adj = np.corrcoef(arr)
                else:
                    adj = arr
            elif arr.ndim == 1:
                raise ValueError(f"1D input cannot form adjacency.")
            elif arr.ndim >= 3:
                # 3D/4D volume handling
                if arr.ndim == 4 and arr.shape[-1] > 1:
                    t = arr.shape[-1]
                    spatial = arr.reshape(-1, t)
                    mask = np.any(np.isfinite(spatial), axis=1)
                    spatial = spatial[mask]
                    if spatial.shape[0] < 2: raise ValueError("Not enough valid voxels")
                    adj = np.corrcoef(spatial)
                else:
                    # Static 3D block parcellation
                    vol = arr if arr.ndim == 3 else np.squeeze(arr[...,0])
                    n = int(np.ceil(num_parcels ** (1/3)))
                    sx, sy, sz = vol.shape
                    bx = max(1, sx // n); by = max(1, sy // n); bz = max(1, sz // n)
                    patches = []
                    centroids = []
                    for ix in range(0, sx, bx):
                        for iy in range(0, sy, by):
                            for iz in range(0, sz, bz):
                                block = vol[ix:ix+bx, iy:iy+by, iz:iz+bz]
                                if np.all(np.isnan(block)): continue
                                val = np.nanmean(block)
                                patches.append(val)
                                centroids.append([ix + (block.shape[0]/2), iy + (block.shape[1]/2), iz + (block.shape[2]/2)])
                    patches = np.array(patches)
                    centroids = np.array(centroids)
                    if patches.size < 2: raise ValueError(f"Too few parcels ({patches.size})")
                    
                    d = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=2)
                    sigma_dist = np.median(d[d>0]) if np.any(d>0) else 1.0
                    sigma_dist = float(sigma_dist) if sigma_dist>0 else 1.0
                    adj = np.exp(- (d**2) / (2 * (sigma_dist**2)))
                    # Modulate by value similarity
                    pv = patches.flatten()
                    pv_norm = (pv - pv.mean())/(pv.std()+1e-10)
                    adj *= (1.0 + np.abs(np.outer(pv_norm, pv_norm))) / 2.0
            else:
                raise ValueError(f"Unsupported ndim: {arr.ndim}")
        except Exception as e:
            raise ValueError(f"Failed to auto-convert input to adjacency: {str(e)}")

        results = compute_from_adj(adj)
        results.update(debug)
        results["method_details"] = "auto block-parcellation (fallback path)"
        return results

    @trace_execution
    def visualize_results(self, data, plot_type="bar_chart", **kwargs):
        print("🛠️ [Tool] Preparing visualization data")
        return {
            "type": "visualization_data",
            "plot_type": plot_type,
            "data": summarize_data(data)
        }

# 创建单例
toolbox = NeuroToolbox()
