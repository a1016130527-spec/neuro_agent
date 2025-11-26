from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_path = "/home/zbr/models/Qwen/Qwen3-30B-A3B-Instruct-2507"
lora_path = "/home/zbr/models/qwen3-30b-planner-lora"
merged_path = "/home/zbr/models/qwen3-30b-planner-merged"

base = AutoModelForCausalLM.from_pretrained(
    base_path,
    torch_dtype="bfloat16",
    device_map="cpu",   # merge 可以在 CPU 上做，虽然会慢一点
    trust_remote_code=True,
)

model = PeftModel.from_pretrained(base, lora_path)
model = model.merge_and_unload()   # ⭐ 把 LoRA 权重真正加回到 base 权重里

model.save_pretrained(merged_path)
tokenizer = AutoTokenizer.from_pretrained(base_path, trust_remote_code=True)
tokenizer.save_pretrained(merged_path)
