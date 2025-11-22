import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from app.api.routes import router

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

# 包含路由
app.include_router(router)

if __name__ == "__main__":
    print("🚀 Starting Modular Neuro-Agent Server...")
    # 如果你的环境支持 reload，可以加 reload=True
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
