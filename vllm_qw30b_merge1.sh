#!/bin/bash
# 文件：~/neuro_agent/vllm_qw30b_merge1.sh

source /home/zbr/miniconda3/etc/profile.d/conda.sh
conda activate neuro

export CUDA_VISIBLE_DEVICES=0,1
export PYTORCH_ALLOC_CONF=expandable_segments:True

vllm serve "/home/zbr/models/qwen3-30b-planner-merged" \
  --port 8001 \
  --tensor-parallel-size 2 \
  --dtype bfloat16 \
  --quantization bitsandbytes \
  --kv-cache-dtype fp8 \
  --max-model-len 3072 \
  --max-num-seqs 1 \
  --max-num-batched-tokens 1024 \
  --enforce-eager \
  --gpu-memory-utilization 0.33 \
  --swap-space 32 \
  --cpu-offload-gb 32 \
  --served-model-name "Qwen3-30B-A3B-Instruct-2507-Planner"
