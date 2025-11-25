import os
from pathlib import Path
from openai import AsyncOpenAI  # <--- 必须是 AsyncOpenAI

# 模型配置
VLLM_API_URL = "http://localhost:8001/v1"
VLLM_API_KEY = "EMPTY"
MODEL_NAME = "Qwen3-30B-A3B-Instruct-2507" # 确保这里和你服务器跑的一致

# 文件路径配置
BASE_DIR = Path(__file__).resolve().parent.parent
UPLOAD_DIR = BASE_DIR / "temp_data"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# OpenAI 客户端单例
client = AsyncOpenAI(api_key=VLLM_API_KEY, base_url=VLLM_API_URL)
