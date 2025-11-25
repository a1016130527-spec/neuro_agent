import os
import json
import asyncio  # <--- 关键修改：必须导入这个标准库
import io       # <--- 关键修改：用于处理字节流
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, Form
from fastapi.responses import StreamingResponse # 关键引入
from fastapi.responses import HTMLResponse

from app.config import UPLOAD_DIR, MODEL_NAME
from app.core.utils import NumpyEncoder
import shutil
from app.core.toolbox import toolbox
from app.agents.planner import planner_agent
from app.agents.executer import executer_agent
import numpy as np

router = APIRouter()

@router.post("/analyze")
async def analyze_endpoint(
    query: str = Form(...),
    file: UploadFile = File(None)
):
    # 1. 保存文件 (代码保持不变)
    file_path = None
    if file:
        upload_dir = "temp_data"
        os.makedirs(upload_dir, exist_ok=True)
        file_path = os.path.join(upload_dir, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    
    # 2. 强制 Inspect (代码保持不变)
    print(f"🕵️ [System] Inspecting file: {file_path}")
    inspection_report = toolbox.inspect_data(file_path)
    print(f"📊 [System] Inspection Report: {inspection_report}")

    # 3. 定义流式生成器 (🔥 重点修改这里)
    async def event_generator():
        plan_json = None
        
        # --- A. 运行 Planner ---
        print("🧠 [Planner] Starting...")
        async for chunk in planner_agent(query, inspection_report):
            if chunk["type"] == "planner_finish":
                plan_json = chunk["plan"]
            
            # 🔥 修正 1: 添加 data: 前缀
            yield f"data: {json.dumps(chunk, cls=NeuroJSONEncoder)}\n\n"

        # --- B. 决策执行 ---
        if plan_json:
            pipeline = plan_json.get("pipeline", [])
            direct_response = plan_json.get("direct_response")

            # 情况 1: 纯问答
            if not pipeline and direct_response:
                 final_res = {"type": "executer_finish", "final_results": {"answer": direct_response}}
                 # 🔥 修正 2: 添加 data: 前缀
                 yield f"data: {json.dumps(final_res, cls=NeuroJSONEncoder)}\n\n"
            
            # 情况 2: 有 Pipeline，启动 Executer
            elif pipeline:
                target_file = inspection_report.get("path")
                print("⚙️ [Executer] Starting...")
                async for exec_chunk in executer_agent(plan_json, target_file):
                    # 🔥 修正 3: 添加 data: 前缀
                    yield f"data: {json.dumps(exec_chunk, cls=NeuroJSONEncoder)}\n\n"
            else:
                err_msg = {"type": "error", "message": "No pipeline generated."}
                # 🔥 修正 4: 添加 data: 前缀
                yield f"data: {json.dumps(err_msg, cls=NeuroJSONEncoder)}\n\n"
        
        # 可选：发送结束信号 (虽然前端目前的逻辑不需要，但符合 SSE 规范)
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

@router.get("/info")
async def get_sys_info():
    return {"model_name": MODEL_NAME}

@router.get("/")
async def read_index():
    # 优先找 static 下的
    idx = Path("static/index.html")
    if idx.exists(): return HTMLResponse(content=idx.read_text(encoding="utf-8"))
    
    # 兼容根目录
    idx_root = Path("index.html")
    if idx_root.exists(): return HTMLResponse(content=idx_root.read_text(encoding="utf-8"))
    
    return HTMLResponse(content="<html><body><h3>Index not found in /static</h3></body></html>")

class NeuroJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        # 1. 处理 Numpy 数组/数值
        if isinstance(obj, (np.ndarray, np.generic)):
            # 如果数组太长，就只摘要一下，防止前端卡死
            if isinstance(obj, np.ndarray) and obj.size > 1000:
                return f"<Large Numpy Array shape={obj.shape}>"
            return obj.tolist()
        
        # 2. 处理 Nibabel 图像对象 (即报错的 Nifti1Image)
        # 使用鸭子类型判断，防止没 import nibabel 报错
        if hasattr(obj, 'header') and hasattr(obj, 'get_fdata'):
            return f"<Nifti1Image Object shape={obj.shape} affine={obj.affine.shape}>"
            
        # 3. 处理其他不认识的对象，统统转字符串
        try:
            return super().default(obj)
        except TypeError:
            return str(obj)