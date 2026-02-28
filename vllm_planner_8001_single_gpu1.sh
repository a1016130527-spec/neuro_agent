#!/usr/bin/env bash
set -euo pipefail

# 只用物理 GPU1（对外仍显示为 device 0，这是正常现象）
export CUDA_VISIBLE_DEVICES=1

# 你日志里提示 PYTORCH_CUDA_ALLOC_CONF 已弃用，改用这个
export PYTORCH_ALLOC_CONF=expandable_segments:True

# 先用 TRITON，稳定一点
export VLLM_ATTENTION_BACKEND=TRITON_ATTN

MODEL_DIR="/home/zbr/models/qwen3-30b-planner-merged"
VLLM_BIN="/home/zbr/miniconda3/envs/neuro/bin/vllm"

# 建议：不要赌环境变量，改用 CLI；max-num-batched-tokens 不要 256；kv-cache 先 auto
exec "$VLLM_BIN" serve "$MODEL_DIR" \
  --served-model-name "Qwen3-30B-A3B-Instruct-2507-Planner" \
  --host 0.0.0.0 --port 8001 \
  --dtype bfloat16 \
  --quantization bitsandbytes \
  --enforce-eager \
  --tensor-parallel-size 1 \
  --disable-custom-all-reduce \
  --gpu-memory-utilization 0.95 \
  --kv-cache-dtype auto \
  --max-model-len 4096 \
  --max-num-batched-tokens 8192 \
  --max-num-seqs 1
