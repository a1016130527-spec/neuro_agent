
vllm serve "/home/zbr/models/qwen3-30b-planner-merged" \
  --port 8001 \
  --tensor-parallel-size 2 \
  --gpu-memory-utilization 0.95 \
  --max-model-len 4096 \
  --trust-remote-code \
  --served-model-name "Qwen3-30B-A3B-Instruct-2507-Planner"
