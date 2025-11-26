# 文件: planner_server.py
# 作用: 启动一个独立的 Planner 服务，使用 Qwen3-30B + LoRA + 4bit 量化

import os
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, Any

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# 复用你原来的 Planner system prompt
from app.core.prompts import PLANNER_SYSTEM_PROMPT

# ======== 配置区域：按你本机路径改 ========
BASE_MODEL_PATH = "/home/zbr/models/Qwen/Qwen3-30B-A3B-Instruct-2507"
LORA_PATH = "/home/zbr/models/qwen3-30b-planner-lora"

# 量化配置: 4bit + nf4 + bf16 计算
quant_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

print(">>> [PlannerServer] Loading tokenizer ...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

print(">>> [PlannerServer] Loading base model (4bit) ...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_PATH,
    trust_remote_code=True,
    quantization_config=quant_config,  # ⭐ 不要再传 load_in_4bit=True，避免冲突
    device_map="auto",                 # 在当前可见 GPU 上自动分配
)

print(">>> [PlannerServer] Loading LoRA adapter ...")
model = PeftModel.from_pretrained(base_model, LORA_PATH)
model.eval()

# ======== FastAPI 定义 ========
app = FastAPI(title="Planner LoRA Service")

class PlanRequest(BaseModel):
    query: str
    inspection_report: Dict[str, Any]

class PlanResponse(BaseModel):
    raw_output: str   # Planner 模型原始输出（字符串）

@app.post("/planner/plan", response_model=PlanResponse)
def plan_endpoint(req: PlanRequest):
    """
    输入:
      - query: 用户自然语言问题
      - inspection_report: 你在主服务里提前算好的 inspect_data 结果

    输出:
      - raw_output: LLM 生成的原始文本（包含 JSON）
    """

    # 和原来 planner_agent 里完全同构的 prompt 结构
    system_report_str = f"""
    [System Auto-Inspection Report]
    - Status: {req.inspection_report.get('has_file')}
    - File Path: {req.inspection_report.get('path')}
    - Recommendation: {req.inspection_report.get('recommendation')}
    """

    user_prompt = f"""
    User Query: {req.query}

    {system_report_str}

    COMMAND: Based on the 'Recommendation' above, generate the JSON execution pipeline immediately.
    You MUST respond with a single JSON object.
    The top-level object MUST contain at least the key "pipeline".
    The "pipeline" MUST be an array of steps, each with: "step", "action", "parameters", and optional "output_var".
    Do NOT add comments or explanations inside the JSON.
    """

    messages = [
        {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    # 用 Qwen 的 chat 模板拼完整文本
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,  # 让模型继续生成 assistant 回复
    )

    inputs = tokenizer(text, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    # 推理参数: 不采样（更稳定），长度控制为 1024
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=False,
            temperature=0.0,
        )

    # 只截取新增 token 部分
    generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return PlanResponse(raw_output=generated_text)
