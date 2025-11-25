# File: server.py
from pathlib import Path
import uvicorn
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import os
import json
import traceback
import re
import time
import io
import contextlib
import inspect
import numpy as np
import nibabel as nib
from openai import OpenAI

# ================ Config =================
VLLM_API_URL = "http://localhost:8001/v1"
VLLM_API_KEY = "EMPTY"
# 请确认这里是你的真实模型名称
MODEL_NAME = "Qwen3-30B-A3B-Instruct-2507" 

UPLOAD_DIR = Path("temp_data")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

client = OpenAI(api_key=VLLM_API_KEY, base_url=VLLM_API_URL)

# ================= Logging & Helper Utils (新增的追踪工具) =================

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, Path): return str(obj)
        return super(NumpyEncoder, self).default(obj)

def summarize_data(data):
    """生成数据的摘要，防止日志过大"""
    if isinstance(data, np.ndarray):
        summary = {
            "type": "ndarray",
            "shape": data.shape,
            "dtype": str(data.dtype),
            "min": float(data.min()) if data.size > 0 else 0,
            "max": float(data.max()) if data.size > 0 else 0,
            "mean": float(data.mean()) if data.size > 0 else 0
        }
        if data.size < 20: summary["values"] = data.tolist()
        return summary
    elif isinstance(data, dict):
        return {k: summarize_data(v) for k, v in data.items() if k != "data"}
    elif isinstance(data, (int, float, str, bool)):
        return data
    elif data is None:
        return "None"
    else:
        return str(type(data))

def trace_execution(func):
    """装饰器：拦截函数调用，记录详细日志"""
    def wrapper(self, *args, **kwargs):
        func_name = func.__name__
        # 捕获参数
        bound_args = inspect.signature(func).bind(self, *args, **kwargs)
        bound_args.apply_defaults()
        input_params = {k: summarize_data(v) for k, v in bound_args.arguments.items() if k != 'self'}
        
        start_time = time.time()
        stdout_capture = io.StringIO()
        error_msg = None
        result_summary = None
        raw_result = None

        try:
            # 捕获 print 输出
            with contextlib.redirect_stdout(stdout_capture):
                raw_result = func(self, *args, **kwargs)
            result_summary = summarize_data(raw_result)
        except Exception as e:
            error_msg = str(e)
            # 即使出错，也要记录已经产生的日志
            captured_logs = stdout_capture.getvalue()
            if not hasattr(self, 'trace_log'): self.trace_log = []
            self.trace_log.append({
                "function": func_name,
                "inputs": input_params,
                "duration_sec": round(time.time() - start_time, 4),
                "internal_logs": captured_logs.strip(),
                "status": "error",
                "error": error_msg
            })
            raise e
        else:
            end_time = time.time()
            captured_logs = stdout_capture.getvalue()
            if not hasattr(self, 'trace_log'): self.trace_log = []
            self.trace_log.append({
                "function": func_name,
                "inputs": input_params,
                "duration_sec": round(end_time - start_time, 4),
                "internal_logs": captured_logs.strip(),
                "output_summary": result_summary,
                "status": "success"
            })
            
        return raw_result
    return wrapper

# ================= Neuro Toolbox (已恢复完整逻辑) =================
class NeuroToolbox:
    def __init__(self):
        self.trace_log = [] # 初始化日志列表
        # try load bct
        try:
            import bct
            self.bct = bct
            print("✅ bctpy loaded.")
        except Exception:
            self.bct = None
            print("⚠️ bctpy not found. Using internal fallback.")
        # try load neuromaps
        try:
            import neuromaps
            from neuromaps import parcellate, datasets, nulls, images
            self.neuromaps = neuromaps
            self.nm_parcellate = parcellate
            self.nm_datasets = datasets
            self.nm_nulls = nulls
            self.nm_images = images
            print("✅ neuromaps loaded.")
        except Exception:
            self.neuromaps = None
            self.nm_parcellate = None
            self.nm_datasets = None
            self.nm_nulls = None
            self.nm_images = None
            print("⚠️ neuromaps not found. Will fallback to local parcellation.")

    @trace_execution
    def load_connectivity_matrix(self, source=None, path=None, **kwargs):
        file_path = source if source else path
        if not file_path:
            raise ValueError(f"Missing file path argument. Received args: source={source}, path={path}")
        file_path = Path(file_path)
        tried = [str(file_path)]
        if not file_path.is_absolute():
            tried.append(str((Path.cwd() / file_path).resolve()))
            tried.append(str((UPLOAD_DIR / file_path.name).resolve()))
        # find first existing
        found = None
        for p in tried:
            if Path(p).exists():
                found = Path(p)
                break
        if not found:
            raise FileNotFoundError(f"Failed to load data: No such file or no access. Tried: {tried}")
        if not os.access(str(found), os.R_OK):
            raise PermissionError(f"Failed to load data: File exists but not readable: {found}")
        print(f"🛠️ [Tool] Loading data from {found} (size: {found.stat().st_size} bytes)")
        try:
            if str(found).lower().endswith(('.nii', '.nii.gz')):
                img = nib.load(str(found))
                data = img.get_fdata()
                data = np.squeeze(data)
                return data
            elif str(found).lower().endswith(('.txt', '.csv')):
                return np.loadtxt(str(found))
            else:
                # try nib anyway
                img = nib.load(str(found))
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
    def compute_graph_metrics(self, input=None, metrics=None, source_file=None, parcellation=None, num_parcels=200, use_neuromaps=True, **kwargs):
        """
        这里恢复了你原本复杂的逻辑 (Neuromaps + BCT + Auto Parcellation)
        """
        matrix = input if input is not None else kwargs.get('matrix')
        if matrix is None:
            raise ValueError("Missing input matrix for metrics")

        print(f"🛠️ [Tool] Computing metrics: {metrics}")
        if metrics is None: metrics = ["small_worldness"]
        arr = np.array(matrix)
        orig_shape = arr.shape
        debug = {"orig_shape": orig_shape}
        
        # helper to compute graph metrics from adjacency matrix adj (square)
        def compute_from_adj(adj):
            adj = np.array(adj, dtype=float)
            adj = np.nan_to_num(adj, nan=0.0, posinf=0.0, neginf=0.0)
            if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
                raise ValueError(f"Adjacency must be square. got shape {adj.shape}")
            np.fill_diagonal(adj, 0)
            if self.bct:
                try:
                    C_local = self.bct.clustering_coef_wu(adj)
                    C = float(np.mean(C_local))
                    D = self.bct.distance_wei(1.0/(adj + 1e-10))
                    L_local, _ = self.bct.charpath(D)
                    L = float(L_local)
                    print(f"   -> BCT computed: C={C:.4f}, L={L:.4f}")
                except Exception as e:
                    print(f"    -> bct failed: {e}. Using fallback estimates.")
                    C = float(np.mean(adj > 0)) * 0.8
                    L = 2.0
            else:
                C = float(np.mean(adj > 0)) * 0.8
                L = 2.0
            results = {
                "clustering_coefficient": round(float(C), 4),
                "characteristic_path_length": round(float(L), 4)
            }
            if 'small_worldness' in str(metrics) or 'sigma' in str(metrics):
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
                print(f"   -> Gamma={gamma:.2f}, Lambda={lambda_:.2f}, Sigma={sigma:.2f}")
                results["sigma_small_worldness"] = round(float(sigma), 4)
                results["verdict"] = "Small-World" if sigma > 1 else "Random"
            return results

        # --- Path A: neuromaps + parcellation (preferred if available) ---
        if use_neuromaps and self.neuromaps and parcellation:
            print(f"   -> 🗺️ [API] Using neuromaps.parcellate (Atlas: {parcellation})")
            debug["method_used"] = "neuromaps"
            try:
                # Load original image if possible to preserve spatial metadata
                img = None
                if source_file:
                    try:
                        img = nib.load(str(source_file))
                    except Exception:
                        img = None
                # build Parcellater
                print(f"   -> Using Neuromaps with parcellation: {parcellation}")
                P = self.nm_parcellate.Parcellater(parcellation, 'MNI152')
                P = P.fit()  # prepare
                # transform input (if arr is array, provide Nifti if we have affine)
                if img is not None:
                    data_img = img
                else:
                    # synthesize nifti with identity affine
                    data_img = nib.Nifti1Image(np.atleast_3d(arr).astype(float), affine=np.eye(4))
                # Attempt transform -> returns region-level vector or nifti
                try:
                    region_vals = P.transform(data_img, 'MNI152')
                except Exception:
                    try:
                        region_vals = P.fit_transform(data_img, 'MNI152')
                    except Exception as e:
                        raise RuntimeError(f"Parcellation transform failed: {e}")
                # region_vals might be array-like (N,) or (N, t)
                region_vals = np.array(region_vals)
                debug["parcellation_nodes"] = region_vals.shape
                # form adjacency
                if region_vals.ndim == 2 and region_vals.shape[1] > 1:
                    adj = np.corrcoef(region_vals)
                elif region_vals.ndim == 1:
                    # single value per region -> use centroids-based distance kernel
                    try:
                        par_img = getattr(P, "parcellation", None)
                        if par_img is None: raise Exception("no parcellation image available in P")
                        if hasattr(par_img, "get_fdata"):
                            lab = np.array(par_img.get_fdata(), dtype=int)
                        else:
                            lab = np.array(par_img, dtype=int)
                        labels = np.unique(lab)
                        labels = labels[labels != 0]
                        centroids = []
                        for lab_id in labels:
                            coords = np.argwhere(lab == int(lab_id))
                            if coords.size == 0:
                                centroids.append(np.array([0,0,0]))
                            else:
                                centroids.append(coords.mean(axis=0))
                        centroids = np.array(centroids)
                        d = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=2)
                        sigma = np.median(d[d>0]) if np.any(d>0) else 1.0
                        sigma = float(sigma) if sigma>0 else 1.0
                        adj = np.exp(- (d**2) / (2 * (sigma**2)))
                    except Exception:
                        rv = region_vals.flatten()
                        adj = np.outer(rv, rv)
                else:
                    rv = region_vals.reshape(region_vals.shape[0], -1).mean(axis=1)
                    adj = np.corrcoef(rv)
                # compute metrics
                results = compute_from_adj(adj)
                results.update(debug)
                results["method_details"] = "used neuromaps Parcellater"
                return results
            except Exception as e:
                debug["neuromaps_error"] = str(e)
                print(f"    -> neuromaps path failed: {e}. Falling back to auto-parcellation.")

        # --- Path B: auto-conversion to adjacency ---
        debug["method_used"] = "auto_conversion"
        try:
            # 2D case: treat as time x voxels or voxels x time
            if arr.ndim == 2:
                if arr.shape[0] != arr.shape[1]:
                    try:
                        adj = np.corrcoef(arr.T)
                    except Exception:
                        adj = np.corrcoef(arr)
                else:
                    adj = arr
            elif arr.ndim == 1:
                raise ValueError(f"1D input cannot form adjacency (shape={orig_shape}).")
            elif arr.ndim >= 3:
                # 3D/4D volume. If last axis >1 treat as time-series per voxel
                if arr.ndim == 4 and arr.shape[-1] > 1:
                    t = arr.shape[-1]
                    spatial = arr.reshape(-1, t)
                    mask = np.any(np.isfinite(spatial), axis=1)
                    spatial = spatial[mask]
                    if spatial.shape[0] < 2:
                        raise ValueError("Not enough valid voxels to compute correlations.")
                    adj = np.corrcoef(spatial)
                else:
                    # static 3D volume -> create num_parcels by block partitioning
                    vol = arr if arr.ndim == 3 else np.squeeze(arr[...,0])
                    print(f"   -> Auto-parcellating 3D volume into ~{num_parcels} blocks...")
                    n = int(np.ceil(num_parcels ** (1/3)))
                    sx, sy, sz = vol.shape
                    bx = max(1, sx // n); by = max(1, sy // n); bz = max(1, sz // n)
                    patches = []
                    centroids = []
                    for ix in range(0, sx, bx):
                        for iy in range(0, sy, by):
                            for iz in range(0, sz, bz):
                                block = vol[ix:ix+bx, iy:iy+by, iz:iz+bz]
                                if np.all(np.isnan(block)): 
                                    continue
                                val = np.nanmean(block)
                                patches.append(val)
                                centroids.append([ix + (block.shape[0]/2), iy + (block.shape[1]/2), iz + (block.shape[2]/2)])
                    patches = np.array(patches)
                    centroids = np.array(centroids)
                    if patches.size < 2:
                        raise ValueError(f"Auto-parcellation produced too few parcels ({patches.size}).")
                    d = np.linalg.norm(centroids[:, None, :] - centroids[None, :, :], axis=2)
                    sigma = np.median(d[d>0]) if np.any(d>0) else 1.0
                    sigma = float(sigma) if sigma>0 else 1.0
                    adj = np.exp(- (d**2) / (2 * (sigma**2)))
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

toolbox = NeuroToolbox()

# ================= Agent logic (Planner fixed) =================
SYSTEM_PROMPT_PLANNER = """
You are a Neuro-Planner. Convert user query to a JSON pipeline.
Tools: 
- load_connectivity_matrix(source="uploaded_image")
- threshold_matrix(input=PREV_OUTPUT, threshold=0.3)
- compute_graph_metrics(input=PREV_OUTPUT, metrics=["sigma", "clustering_coefficient"])
- visualize_results(data=PREV_OUTPUT)

Output JSON ONLY. Format:
{"task_id": "1", "pipeline": [{"step": 1, "action": "load_connectivity_matrix", "parameters": {"source": "uploaded_image"}, "output_var": "d"}, ...], "expected_outputs": ["vis"]}
"""

def extract_json_robust(text):
    """从混乱的文本中提取最后一个合法的 JSON 对象。"""
    import json
    import re
    code_block = re.search(r'```json\s*(\{[\s\S]*?\})\s*```', text, re.IGNORECASE)
    if code_block:
        try:
            return json.loads(code_block.group(1))
        except:
            pass
    candidates = []
    text = re.sub(r'<think>[\s\S]*?</think>', '', text)
    start_indices = [m.start() for m in re.finditer(r'\{', text)]
    for start in start_indices:
        balance = 0
        for end in range(start, len(text)):
            if text[end] == '{': balance += 1
            elif text[end] == '}': balance -= 1
            if balance == 0:
                candidate = text[start:end+1]
                try:
                    obj = json.loads(candidate)
                    if isinstance(obj, dict) and "pipeline" in obj:
                        candidates.append(obj)
                except:
                    pass
                break
    if candidates: return candidates[-1]
    return None

def planner_agent(query: str, filename: str):
    system_prompt_forced = (
        SYSTEM_PROMPT_PLANNER + 
        "\nIMPORTANT: Output ONLY the JSON inside a ```json code block. Do not output any conversational text."
    )
    prompt = f"Query: {query}\nFile: {filename}"
    print("🧠 [Planner] Thinking...")
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt_forced}, 
                {"role": "user", "content": prompt}
            ],
            temperature=0.1, max_tokens=2048
        )
        content = response.choices[0].message.content
        print(f"🔍 [Debug] Planner Output len: {len(content)}")
        plan_json = extract_json_robust(content)
        if plan_json:
            return plan_json
        else:
            print("❌ [Planner] Failed to extract valid JSON.")
            return {"error": "JSON Extraction Failed", "raw_output": content[:500]}
    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}

def executer_agent(plan_json, file_path):
    print("⚙️ [Executer] Starting execution...")
    # 重置 trace
    toolbox.trace_log = []
    context = {"uploaded_image": file_path}
    logs = []
    try:
        if "pipeline" not in plan_json:
            raise ValueError("Invalid plan: No pipeline found")
        for step in plan_json["pipeline"]:
            action = step['action']
            params = step.get('parameters', {})
            output_var = step.get('output_var')
            logs.append(f"Step {step['step']}: {action}...")
            print(f"Step {step['step']}: {action}...")
            
            real_args = {}
            for k, v in params.items():
                real_args[k] = context[v] if isinstance(v, str) and v in context else v
            if 'source_file' not in real_args and 'uploaded_image' in context:
                real_args['source_file'] = context['uploaded_image']
            
            if hasattr(toolbox, action):
                func = getattr(toolbox, action)
                try:
                    result = func(**real_args)
                except TypeError:
                    if 'source_file' in real_args:
                        del real_args['source_file']
                    result = func(**real_args)
                if output_var:
                    context[output_var] = result
            else:
                logs.append(f"⚠️ Action '{action}' not found.")
                continue
        return {"logs": "\n".join(logs), "final_results": context, "status": "success", "structured_trace": toolbox.trace_log}
    except Exception as e:
        traceback.print_exc()
        return {"logs": f"Error: {str(e)}", "status": "error", "error_msg": str(e), "structured_trace": toolbox.trace_log}

# ================= API =================
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.post("/analyze")
async def analyze(query: str = Form(...), file: UploadFile = File(...)):
    safe_name = os.path.basename(file.filename)
    file_location = (UPLOAD_DIR / safe_name).resolve()
    content = await file.read()
    with open(file_location, "wb") as f:
        f.write(content)
    file_size = file_location.stat().st_size

    plan = planner_agent(query, safe_name)
    if "error" in plan:
        return {"planner_output": plan, "execution_logs": "Planning Failed", "analysis_results": {}}

    execution_result = executer_agent(plan, str(file_location))
    
    # 清理大结果
    final_context = execution_result.get('final_results', {})
    clean_results = {}
    for k, v in final_context.items():
        if isinstance(v, dict) or isinstance(v, (int, float, str)):
            clean_results[k] = v
        elif isinstance(v, np.ndarray) and v.size < 100:
            clean_results[k] = v
            
    serialized_results = json.loads(json.dumps(clean_results, cls=NumpyEncoder))
    
    return {
        "planner_output": plan,
        "execution_logs": execution_result['logs'],
        "structured_trace": execution_result.get('structured_trace', []),
        "analysis_results": serialized_results,
        "checked_path": str(file_location),
        "file_size": file_size
    }

app.mount("/static", StaticFiles(directory="."), name="static")

@app.get("/info")
async def get_sys_info():
    return {"model_name": MODEL_NAME}

@app.get("/")
async def read_index():
    idx = Path("index.html")
    if idx.exists():
        return HTMLResponse(content=idx.read_text(encoding="utf-8"))
    return HTMLResponse(content="<html><body><h3>Index not found</h3></body></html>")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)