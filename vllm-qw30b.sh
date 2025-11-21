
vllm serve "/home/zbr/models/Qwen/Qwen3-30B-A3B-Thinking-2507-FP8" \
  --port 8001 \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.85 \
  --max-model-len 8192 \
  --trust-remote-code \
  --served-model-name "Qwen3-30B-A3B-Thinking-2507"
