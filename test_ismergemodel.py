from transformers import AutoModelForCausalLM

path = "/home/zbr/models/qwen3-30b-planner-merged"

model = AutoModelForCausalLM.from_pretrained(
    path,
    device_map="meta",   # 不真的把权重搬到 GPU，仅做结构检查
)

print("模型类型:", type(model))
print("torch_dtype:", getattr(model.config, "torch_dtype", None))
print("是否有 peft / lora 结构:", any(
    "lora" in name.lower() for name, _ in model.named_modules()
))
