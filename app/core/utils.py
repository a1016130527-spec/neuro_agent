import json
import time
import io
import contextlib
import inspect
import re
import os
import numpy as np
from pathlib import Path

# 定义你希望自动搜索的目录列表
SEARCH_DIRS = [
    "temp_data",           # 你刚刚查到的文件位置
    "uploads",             # 常见上传目录
    "data",                # 数据目录
    ".",                   # 当前目录
    # "/absolute/path/to/somewhere" # 也可以加绝对路径
]

def smart_resolve_path(value):
    """
    如果 value 是一个字符串，并且在搜索目录中存在同名文件，
    则返回该文件的完整路径；否则返回原值。
    """
    if not isinstance(value, str):
        return value
        
    # 如果已经是绝对路径且存在，直接返回
    if os.path.isabs(value) and os.path.exists(value):
        return value

    # 遍历搜索目录
    for directory in SEARCH_DIRS:
        # 拼接路径
        candidate = os.path.join(directory, value)
        if os.path.exists(candidate):
            # 找到了！返回修正后的路径
            # print(f"🔍 [Path Resolver] Resolved '{value}' -> '{candidate}'")
            return candidate
            
    # 没找到，原样返回，交给工具函数自己去报错
    return value

def resolve_step_args(kwargs):
    """
    递归处理参数字典，将里面的文件名替换为真实路径。
    支持字符串、字符串列表。
    """
    new_kwargs = {}
    for k, v in kwargs.items():
        if isinstance(v, str):
            new_kwargs[k] = smart_resolve_path(v)
        elif isinstance(v, list):
            # 如果参数是文件列表 ["f1.nii", "f2.nii"]
            new_kwargs[k] = [smart_resolve_path(item) for item in v]
        else:
            new_kwargs[k] = v
    return new_kwargs

class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.ndarray): return obj.tolist()
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, Path): return str(obj)
        return super(NumpyEncoder, self).default(obj)

def summarize_data(data):
    """防止日志过大，只保留摘要"""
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
    """核心装饰器：记录输入、输出、Print内容、耗时"""
    def wrapper(self, *args, **kwargs):
        func_name = func.__name__
        bound_args = inspect.signature(func).bind(self, *args, **kwargs)
        bound_args.apply_defaults()
        input_params = {k: summarize_data(v) for k, v in bound_args.arguments.items() if k != 'self'}
        
        start_time = time.time()
        stdout_capture = io.StringIO()
        error_msg = None
        result_summary = None
        raw_result = None

        try:
            with contextlib.redirect_stdout(stdout_capture):
                raw_result = func(self, *args, **kwargs)
            result_summary = summarize_data(raw_result)
        except Exception as e:
            error_msg = str(e)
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

def extract_json_robust(text):
    """从 LLM 输出中提取 JSON"""
    # 1. 尝试 Markdown 代码块
    code_block = re.search(r'```json\s*(\{[\s\S]*?\})\s*```', text, re.IGNORECASE)
    if code_block:
        try: return json.loads(code_block.group(1))
        except: pass
    
    # 2. 暴力搜索
    text = re.sub(r'<think>[\s\S]*?</think>', '', text)
    candidates = []
    start_indices = [m.start() for m in re.finditer(r'\{', text)]
    for start in start_indices:
        balance = 0
        for end in range(start, len(text)):
            if text[end] == '{': balance += 1
            elif text[end] == '}': balance -= 1
            if balance == 0:
                try:
                    obj = json.loads(text[start:end+1])
                    if isinstance(obj, dict) and "pipeline" in obj:
                        candidates.append(obj)
                except: pass
                break
    return candidates[-1] if candidates else None
