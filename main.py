import requests
from functools import partial

# 保存原始的 get 方法
_original_get = requests.get

def patched_get(url, *args, **kwargs):
    """
    劫持 requests.get 请求，如果是 GitHub 的资源，自动替换为加速镜像。
    """
    # 检查是否是 GitHub 的 raw 资源
    if "raw.githubusercontent.com" in url:
        print(f"⚡ [加速生效] 正在通过镜像下载: {url}")
        # 使用 ghproxy.net (或其他可用的 GitHub 加速服务)
        # 也可以换成: https://fastgit.org/ 等
        new_url = "https://mirror.ghproxy.com/" + url
        try:
            return _original_get(new_url, *args, **kwargs)
        except Exception as e:
            print(f"⚠️ 镜像下载失败，尝试回退到原始地址: {e}")
            return _original_get(url, *args, **kwargs)
            
    return _original_get(url, *args, **kwargs)

# 覆盖 requests.get，让 nilearn 使用我们的加速逻辑
requests.get = patched_get
requests.Session.get = patched_get  # nilearn 有时会用 Session

import os  # <--- 新增
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse # <--- 新增
from app.api.routes import router
from fastapi import APIRouter, UploadFile, File, Form
from fastapi.responses import StreamingResponse
import shutil
import json
from app.core.toolbox import toolbox
from app.agents.planner import planner_agent
from app.agents.executer import executer_agent

app = FastAPI()

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载静态文件
app.mount("/static", StaticFiles(directory="static"), name="static")
app.mount("/temp_data", StaticFiles(directory="temp_data"), name="temp_data")

# 2. 【新增】专门处理 favicon.ico 的路由
@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    # 假设你的图标文件放在 static/favicon.ico
    # 如果你没有这个文件，浏览器还是会 404，但这是合法的逻辑
    file_path = "static/favicon.ico"
    if os.path.exists(file_path):
        return FileResponse(file_path)
    return {"error": "File not found"}, 404

# 包含路由
app.include_router(router)

if __name__ == "__main__":
    print("🚀 Starting Modular Neuro-Agent Server...")
    # 如果你的环境支持 reload，可以加 reload=True
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
