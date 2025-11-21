export HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
export CUDA_VISIBLE_DEVICES=1
#!/bin/bash

MODEL_PATH="/home/zbr/neuro_agent/model_weights/qwen/Qwen2___5-14B-Instruct-AWQ"

echo "Loading model from: $MODEL_PATH on GPU 1..."
echo "----------------------------------------"
echo "正在检查模型路径: $MODEL_PATH"
if [ -d "$MODEL_PATH" ]; then
    echo "✅ 路径存在！包含以下文件："
    ls -l "$MODEL_PATH" | grep ".json"
else
    echo "❌ 错误：路径不存在！请检查拼写！"
    exit 1
fi
echo "----------------------------------------"


python3 -m vllm.entrypoints.openai.api_server \
    --model $MODEL_PATH \
    --quantization awq \
    --dtype half \
    --port 8001 \
    --gpu-memory-utilization 0.55 \
    --max-model-len 4096 \
    --served-model-name "Qwen/Qwen2.5-14B-Instruct-AWQ"
