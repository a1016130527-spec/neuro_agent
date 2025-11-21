from vllm import LLM, SamplingParams

# 替换为你的真实路径
model_path = "/home/zbr/neuro_agent/model_weights/qwen/Qwen2___5-14B-Instruct-AWQ"

print(f"🔵 正在尝试加载模型: {model_path}")

try:
    # 尝试初始化推理引擎
    llm = LLM(model=model_path, quantization="awq", dtype="half", gpu_memory_utilization=0.8)
    print("✅ 模型加载成功！文件是完整的。")
    
    # 简单测试生成
    prompts = ["Hello, are you working?"]
    sampling_params = SamplingParams(temperature=0.8, top_p=0.95)
    outputs = llm.generate(prompts, sampling_params)
    print(f"🟢 模型回复: {outputs[0].outputs[0].text}")

except Exception as e:
    print("\n❌ 模型加载失败！原因如下：")
    print("--------------------------------------------------")
    print(e)
    print("--------------------------------------------------")
