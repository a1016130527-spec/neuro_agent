# 文件: test_planner_lora.py
# 用法：在 planner_lora 环境下运行：
#   (planner_lora) python test_planner_lora.py

import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

# ===== 路径配置：和训练时保持一致 =====
BASE_MODEL = "/home/zbr/models/Qwen/Qwen3-30B-A3B-Instruct-2507"
LORA_DIR   = "/home/zbr/models/qwen3-30b-planner-lora"

# ✅ 用你项目里“真实在线上使用”的完整 PLANNER_SYSTEM_PROMPT
from app.core.prompts import PLANNER_SYSTEM_PROMPT


def build_messages_for_query(query: str, inspection_report: dict):
    """
    完全模拟 planner_agent 里构造 user message 的方式。
    只要你的 planner_agent 以后改了这里的模板，也一起改，就可以保证
    LoRA 测试和线上行为是一致的。
    """
    system_report_str = f"""
[System Auto-Inspection Report]
- Status: {inspection_report.get('has_file')}
- File Path: {inspection_report.get('path')}
- Recommendation: {inspection_report.get('recommendation')}
"""

    # 这里保持和你现在 planner 里一样的结构（可以按你真实代码微调）
    user_prompt = f"""
User Query: {query}

{system_report_str}
"""

    messages = [
        {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
        {"role": "user",   "content": user_prompt},
    ]
    return messages


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"  # 和训练时一致
    torch.cuda.empty_cache()

    print(">>> Loading base model + LoRA ...")

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        trust_remote_code=True,
        quantization_config=bnb_config,
        device_map="auto",
    )

    model = PeftModel.from_pretrained(base_model, LORA_DIR)
    model.eval()

    # ===== 构造一个“真实场景”的测试 Query =====
    query = "请根据上传的脑图进行自动图谱匹配与注释"
    inspection_report = {
        "has_file": True,
        "path": "temp_data/functional_connectivity_0_0_0.nii.gz",
        "recommendation": "branch_static_map",
    }

    messages = build_messages_for_query(query, inspection_report)

    # 用 Qwen 的 chat 模板来转成文本
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,  # 让模型从 assistant 开始生成
    )

    inputs = tokenizer(text, return_tensors="pt")
    input_len = inputs["input_ids"].shape[1]

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,      # 用 greedy，看它最“确定”的行为
        )

    gen_ids = outputs[0][input_len:]  # 截取新生成部分
    decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)

    print("\n===== ASSISTANT RAW JSON (LoRA + 真实PROMPT) =====")
    print(decoded)
    print("==================================================")


if __name__ == "__main__":
    main()
