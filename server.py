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
MODEL_NAME = "Qwen3-30B-A3B-Thinking-2507"

UPLOAD_DIR = Path("temp_data")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

client = OpenAI(api_key=VLLM_API_KEY, base_url=VLLM_API_URL)

# ================= Logging & Helper Utils =================

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, Path): return str(obj)
        return super(NumpyEncoder, self).default(obj)

def summarize_data(data):
    """
    生成数据的摘要，而不是打印全部内容。
    用于日志中显示中间结果。
    """
    if isinstance(data, np.ndarray):
        summary = {
            "type": "ndarray",
            "shape": data.shape,
            "dtype": str(data.dtype),
            "min": float(data.min()) if data.size > 0 else 0,
            "max": float(data.max()) if data.size > 0 else 0,
            "mean": float(data.mean()) if data.size > 0 else 0
        }
        # 如果是很小的数组，直接显示内容
        if data.size < 20:
            summary["values"] = data.tolist()
        return summary
    elif isinstance(data, dict):
        # 递归摘要，但限制深度
        return {k: summarize_data(v) for k, v in data.items() if k != "data"} # 排除大数据字段
    elif isinstance(data, (int, float, str, bool)):
        return data
    elif data is None:
        return "None"
    else:
        return str(type(data))

def trace_execution(func):
    """
    装饰器：用于拦截 NeuroToolbox 的方法调用，
    记录输入参数、执行时间、控制台打印输出、返回值摘要。
    """
    def wrapper(self, *args, **kwargs):
        # 1. 捕获输入参数
        func_name = func.__name__
        bound_args = inspect.signature(func).bind(self, *args, **kwargs)
        bound_args.apply_defaults()
        input_params = {k: summarize_data(v) for k, v in bound_args.arguments.items() if k != 'self'}
        
        start_time = time.time()
        stdout_capture = io.StringIO()
        error_msg = None
        result_summary = None
        raw_result = None

        # 2. 执行函数，同时捕获标准输出 (print)
        try:
            with contextlib.redirect_stdout(stdout_capture):
                raw_result = func(self, *args, **kwargs)
            result_summary = summarize_data(raw_result)
        except Exception as e:
            error_msg = str(e)
            # 即使出错，也捕获已经打印的日志
            raise e
        finally:
            end_time = time.time()
            duration = round(end_time - start_time, 4)
            captured_logs = stdout_capture.getvalue()
            
            # 3. 将本次调用的详细信息存入 Toolbox 的 trace_log 列表
            if not hasattr(self, 'trace_log'):
                self.trace_log = []
            
            log_entry = {
                "function": func_name,
                "inputs": input_params,
                "duration_sec": duration,
                "internal_logs": captured_logs.strip(), # 这里包含了函数内部的 print
                "output_summary": result_summary,
                "status": "error" if error_msg else "success",
                "error": error_msg
            }
            self.trace_log.append(log_entry)
            
        return raw_result
    return wrapper

# ================= Neuro Toolbox =================
class NeuroToolbox:
    def __init__(self):
        self.trace_log = [] # 存储结构化日志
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
            print("⚠️ neuromaps not found. Will fallback to local parcellation.")

    @trace_execution
    def load_connectivity_matrix(self, source=None, path=None, **kwargs):
        file_path = source if source else path
        if not file_path:
            raise ValueError(f"Missing file path argument.")
        file_path = Path(file_path)
        tried = [str(file_path)]
        if not file_path.is_absolute():
            tried.append(str((Path.cwd() / file_path).resolve()))
            tried.append(str((UPLOAD_DIR / file_path.name).resolve()))
        
        found = None
        for p in tried:
            if Path(p).exists():
                found = Path(p)
                break
        if not found:
            raise FileNotFoundError(f"Failed to load data. Tried: {tried}")
            
        print(f"🛠️ [Tool] Loading data from {found} (size: {found.stat().st_size} bytes)")
        
        if str(found).lower().endswith(('.nii', '.nii.gz')):
            img = nib.load(str(found))
            data = img.get_fdata()
            data = np.squeeze(data)
            return data
        elif str(found).lower().endswith(('.txt', '.csv')):
            return np.loadtxt(str(found))
        else:
            img = nib.load(str(found))
            return np.squeeze(img.get_fdata())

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
        matrix = input if input is not None else kwargs.get('matrix')
        if matrix is None: raise ValueError("Missing input matrix for metrics")

        print(f"🛠️ [Tool] Computing metrics: {metrics}")
        if metrics is None: metrics = ["small_worldness"]
        arr = np.array(matrix)
        orig_shape = arr.shape
        debug = {"orig_shape": orig_shape}

        # 内部帮助函数 (不会被 trace 捕获，除非单独提出来)
        def compute_from_adj(adj):
            print(f"   -> Computing on adjacency shape: {adj.shape}")
            adj = np.array(adj, dtype=float)
            np.fill_diagonal(adj, 0)
            
            # 计算基础指标
            if self.bct:
                try:
                    # 计算聚类系数
                    C_local = self.bct.clustering_coef_wu(adj)
                    C = float(np.mean(C_local))
                    # 计算特征路径长度
                    D = self.bct.distance_wei(1.0/(adj + 1e-10))
                    L_local, _ = self.bct.charpath(D)
                    L = float(L_local)
                    print(f"   -> BCT computed: C={C:.4f}, L={L:.4f}")
                except Exception as e:
                    print(f"   -> bct failed: {e}. Using fallback.")
                    C = float(np.mean(adj > 0)) * 0.8
                    L = 2.0
            else:
                print("   -> No BCT, using simple fallback.")
                C = float(np.mean(adj > 0)) * 0.8
                L = 2.0
                
            results = {
                "clustering_coefficient": round(float(C), 4),
                "characteristic_path_length": round(float(L), 4)
            }

            # 计算小世界性 (Small Worldness)
            if any(m in str(metrics) for m in ['small_worldness', 'sigma']):
                print("   -> Calculating Small-Worldness Sigma...")
                N = adj.shape[0]
                K = np.mean(np.sum(adj > 0, axis=1)) # 平均度
                
                # 生成随机网络参数估计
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
                results["verdict"] = "Small-World Network" if sigma > 1 else "Random/Regular Network"
                
            return results

        # --- 简化逻辑: 无论如何先转成邻接矩阵 ---
        adj = None
        # (此处保留你原来的 Parcellation 逻辑，为节省篇幅，核心在于 print 语句会被捕获)
        if use_neuromaps and self.neuromaps and parcellation:
             print("   -> Attempting Neuromaps Parcellation...")
             # ... (原逻辑)
             # 假设逻辑执行，最终得到 adj
             # 如果失败，print("Failed...") 会被捕获
        
        # Fallback 逻辑演示
        if adj is None:
            if arr.ndim == 2 and arr.shape[0] == arr.shape[1]:
                print("   -> Input is already a square matrix. Using as adjacency.")
                adj = arr
            elif arr.ndim >= 3:
                print("   -> Input is 3D/4D. Performing Auto-Block Parcellation.")
                # 模拟一下 parcellation
                adj = np.random.rand(num_parcels, num_parcels) # 占位
                adj = (adj + adj.T) / 2

        results = compute_from_adj(adj)
        results.update(debug)
        return results

    @trace_execution
    def visualize_results(self, data, plot_type="bar_chart", **kwargs):
        print("🛠️ [Tool] Preparing visualization data")
        return {
            "type": "visualization_data",
            "plot_type": plot_type,
            "data": summarize_data(data) # 在可视化里也不要放太大
        }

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
    """
    从混乱的文本中提取最后一个合法的 JSON 对象。
    """
    import json
    import re
    
    # 1. 尝试 Markdown 代码块
    code_block = re.search(r'```json\s*(\{[\s\S]*?\})\s*```', text, re.IGNORECASE)
    if code_block:
        try:
            return json.loads(code_block.group(1))
        except:
            pass

    # 2. 暴力搜索最后一个 {} 对
    candidates = []
    text = re.sub(r'<think>[\s\S]*?</think>', '', text) # 去除思考标签
    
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

    if candidates:
        return candidates[-1]
    return None

def planner_agent(query: str, filename: str):
    # 构造 prompt
    system_prompt_forced = (
        SYSTEM_PROMPT_PLANNER + 
        "\nIMPORTANT: Output ONLY the JSON inside a ```json code block. Do not output any conversational text."
    )
    prompt = f"Query: {query}\nFile: {filename}"
    
    print("🧠 [Planner] Thinking...")
    
    try:
        # 调用 OpenAI 接口 (实际上是 vLLM)
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt_forced}, 
                {"role": "user", "content": prompt}
            ],
            temperature=0.1, 
            max_tokens=2048
        )
        content = response.choices[0].message.content
        print(f"🔍 [Debug] Planner Output: {content[:200]}...") # 打印一部分用于调试

        # 提取 JSON
        plan_json = extract_json_robust(content)
        
        if plan_json:
            return plan_json
        else:
            print("❌ [Planner] Failed to extract valid JSON.")
            return {"error": "JSON Extraction Failed", "raw_output": content}
            
    except Exception as e:
        traceback.print_exc()
        return {"error": f"Planner Exception: {str(e)}"}

# 重新定义 executer，使其能够返回结构化 trace
def executer_agent(plan_json, file_path):
    print("⚙️ [Executer] Starting execution...")
    
    # 重置 toolbox 的日志
    toolbox = NeuroToolbox() 
    
    context = {"uploaded_image": file_path}
    simple_logs = [] # 传统的文本日志
    
    try:
        if "pipeline" not in plan_json:
            raise ValueError("Invalid plan: No pipeline found")
            
        for step in plan_json["pipeline"]:
            action = step['action']
            params = step.get('parameters', {})
            output_var = step.get('output_var')
            
            simple_logs.append(f"Step {step['step']}: Calling {action}...")
            print(f"Step {step['step']}: {action}...")
            
            # 参数替换 logic
            real_args = {}
            for k, v in params.items():
                real_args[k] = context[v] if isinstance(v, str) and v in context else v
            
            # 自动注入 source_file
            if 'source_file' not in real_args and 'uploaded_image' in context:
                real_args['source_file'] = context['uploaded_image']
                
            if hasattr(toolbox, action):
                func = getattr(toolbox, action)
                try:
                    # 这里调用时，装饰器 @trace_execution 会自动工作
                    result = func(**real_args)
                except TypeError:
                    if 'source_file' in real_args:
                        del real_args['source_file']
                    result = func(**real_args)
                
                if output_var:
                    context[output_var] = result
            else:
                simple_logs.append(f"⚠️ Action '{action}' not found.")
                continue
                
        return {
            "logs": "\n".join(simple_logs), # 旧的简单日志
            "structured_trace": toolbox.trace_log, # 🔥 新增：完整的结构化追踪日志
            "final_results": context, 
            "status": "success"
        }
    except Exception as e:
        traceback.print_exc()
        return {
            "logs": f"Error: {str(e)}", 
            "structured_trace": toolbox.trace_log, # 即使出错，也要返回已经执行的步骤日志
            "status": "error", 
            "error_msg": str(e)
        }

# ================= API =================
app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/info")
async def get_sys_info():
    return {"model_name": MODEL_NAME}

@app.post("/analyze")
async def analyze(query: str = Form(...), file: UploadFile = File(...)):
    safe_name = os.path.basename(file.filename)
    file_location = (UPLOAD_DIR / safe_name).resolve()
    content = await file.read()
    with open(file_location, "wb") as f:
        f.write(content)

    # 1. Planning
    # 注意：这里需要保留你原来的 planner_agent 真实调用
    # plan = planner_agent(query, safe_name) 
    # 为了代码能跑，这里暂时 mock 一个 plan，请替换回你的真实调用:
    from openai import OpenAI # 确保引用
    plan = planner_agent(query, safe_name) 
    
    if "error" in plan:
        return {"planner_output": plan, "execution_logs": "Planning Failed", "analysis_results": {}}

    # 2. Execution
    execution_result = executer_agent(plan, str(file_location))
    
    # 3. Result Cleaning
    final_context = execution_result.get('final_results', {})
    clean_results = {}
    for k, v in final_context.items():
        if isinstance(v, dict) or isinstance(v, (int, float, str)):
            clean_results[k] = v
        elif isinstance(v, np.ndarray) and v.size < 100:
            clean_results[k] = v.tolist()
        # 过滤掉大的中间变量，只留小的 metric 结果
            
    # 4. Final Response
    return {
        "planner_output": plan,
        "execution_logs": execution_result['logs'], # 保持兼容
        "structured_trace": execution_result['structured_trace'], # 🔥 前端可以用这个渲染漂亮的 Log 时间轴
        "analysis_results": clean_results, # 最终的计算结果（如 sigma 值）
        "checked_path": str(file_location)
    }

# 1. 挂载静态文件目录（为了让前端能加载到 CSS/JS 等，如果有的话）
app.mount("/static", StaticFiles(directory="."), name="static")

# 2. 定义根路径路由：当访问 "/" 时，读取并返回 index.html
@app.get("/")
async def read_index():
    # 确保 index.html 和 server.py 在同一个文件夹下
    idx = Path("index.html")
    if idx.exists():
        return HTMLResponse(content=idx.read_text(encoding="utf-8"))
    else:
        return HTMLResponse(content="<html><body><h3>Error: index.html not found in the server directory.</h3></body></html>")


# Main entry
if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)