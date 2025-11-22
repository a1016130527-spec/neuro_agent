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
from app.agents.planner import planner_agent
from app.agents.executer import executer_agent

router = APIRouter()

@router.post("/analyze")
async def analyze(query: str = Form(...), file: UploadFile = File(...)):
    safe_name = os.path.basename(file.filename)
    file_location = UPLOAD_DIR / safe_name
    content = await file.read()
    with open(file_location, "wb") as f:
        f.write(content)
    
    # 定义异步生成器，负责串联整个流程
    async def event_generator():
        plan_json = None
        
        # 1. Planner 阶段
        # 这里的 planner_agent_stream 是同步生成器，我们在 async 函数里迭代它
        # 为了不阻塞主线程，通常 LLM IO 应该用异步，但 openai 库的 sync stream 也够快
        # 如果卡顿，可以用 asyncio.to_thread 包装
        
        for chunk in planner_agent(query, safe_name):
            # 发送 SSE 格式数据: data: JSON_STRING\n\n
            if chunk['type'] == 'planner_finish':
                plan_json = chunk['plan']
            
            yield f"data: {json.dumps(chunk)}\n\n"
            await asyncio.sleep(0.01) # 让出一点控制权，保证流顺畅

        # 如果 Planner 失败，直接结束
        if not plan_json:
            return

        # 2. Executer 阶段
        for chunk in executer_agent(plan_json, str(file_location)):
            # 对最终结果做 Numpy 序列化处理
            if chunk['type'] == 'executer_finish':
                final = chunk.get('final_results', {})
                clean = {}
                for k, v in final.items():
                    if isinstance(v, (dict, int, float, str)): clean[k] = v
                    elif hasattr(v, 'size') and v.size < 100: clean[k] = v
                
                # 替换原始的大对象，只发清洗后的
                chunk['final_results'] = clean
                # 使用 NumpyEncoder 序列化
                json_str = json.dumps(chunk, cls=NumpyEncoder)
                yield f"data: {json_str}\n\n"
            else:
                yield f"data: {json.dumps(chunk)}\n\n"
            
            await asyncio.sleep(0.01)

        # 3. 结束信号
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
