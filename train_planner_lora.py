# 文件: train_planner_lora.py

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:256"

import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

# ==============================
# 0. 路径配置（根据你本机情况改）
# ==============================
# 一定要指向「非 FP8」版本的 30B Instruct
MODEL_NAME_OR_PATH = "/home/zbr/models/Qwen/Qwen3-30B-A3B-Instruct-2507"
DATA_PATH = "data/planner_lora_train.jsonl"
OUTPUT_DIR = "/home/zbr/models/qwen3-30b-planner-lora"

print(">>> Using base model:", MODEL_NAME_OR_PATH)

# ==============================
# 1. Tokenizer
# ==============================
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME_OR_PATH, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# ==============================
# 2. 4bit 量化配置（双卡）
# ==============================
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

# 让 HF 自动把模型切到 2 张卡上
# 注意：保证 CUDA_VISIBLE_DEVICES=0,1
max_memory = {
    0: "22GiB",
    1: "22GiB",
}

print(">>> Loading base model with 4bit quantization on 2 GPUs ...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME_OR_PATH,
    trust_remote_code=True,
    quantization_config=quantization_config,
    device_map="auto",     # 让 HF 根据 max_memory 自动切分到 0/1 两张卡
    max_memory=max_memory,
)

# 准备 QLoRA 训练
model = prepare_model_for_kbit_training(model)

# LoRA 配置可以适当小一点，减少显存压力
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ==============================
# 3. 加载数据集
# ==============================
dataset = load_dataset("json", data_files=DATA_PATH, split="train")

def format_example(messages):
    """
    messages: List[{"role": "...", "content": "..."}]
    按 Qwen chat 模板拼成一个完整样本（含 system/user/assistant）
    """
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,  # SFT: 输入中包含 assistant 回复
    )
    return text

def preprocess_function(batch):
    texts = [format_example(m) for m in batch["messages"]]
    enc = tokenizer(
        texts,
        max_length=2048,
        truncation=True,
        padding="max_length",
    )
    enc["labels"] = enc["input_ids"].copy()
    return enc

print(">>> Tokenizing dataset ...")
tokenized_dataset = dataset.map(
    preprocess_function,
    batched=True,
    remove_columns=dataset.column_names,
)

# ==============================
# 4. 训练配置
# ==============================
training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    per_device_train_batch_size=1,     # 每卡 batch=1
    gradient_accumulation_steps=8,     # 累积到等效 batch=8
    num_train_epochs=3,
    learning_rate=1e-4,
    fp16=False,
    bf16=True,                         # 4090 支持 bf16
    logging_steps=5,
    save_steps=200,
    save_total_limit=2,
    optim="paged_adamw_8bit",          # 8bit optimizer，省显存
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    report_to="none",
    gradient_checkpointing=True,
)

# （某些版本需要手动打开）
model.config.use_cache = False
model.gradient_checkpointing_enable()

# ==============================
# 5. Trainer
# ==============================
from transformers import Trainer

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    tokenizer=tokenizer,
)

if __name__ == "__main__":
    trainer.train()
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(">>> LoRA adapter saved to", OUTPUT_DIR)
