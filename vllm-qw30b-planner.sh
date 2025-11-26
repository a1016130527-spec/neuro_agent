#!/bin/bash
# 文件：~/neuro_agent/vllm-qw30b-planner.sh

source /home/zbr/miniconda3/etc/profile.d/conda.sh
conda activate neuro

# 可选：限制只用两块卡
export CUDA_VISIBLE_DEVICES=0,1

# 可选：调一调 allocator，减少碎片
export PYTORCH_ALLOC_CONF=expandable_segments:True

# 如不想允许运行时动态热插 LoRA，就不用这个环境变量
# export VLLM_ALLOW_RUNTIME_LORA_UPDATING=True

vllm serve /home/zbr/models/Qwen/Qwen3-30B-A3B-Instruct-2507-FP8 \
  --port 8001 \
  --tensor-parallel-size 2 \
  --max-model-len 4096 \
  --trust-remote-code \
  --gpu-memory-utilization 0.8 \
  --enforce-eager \
  --served-model-name Qwen3-30B-A3B-Instruct-2507 \
  --enable-lora \
  --lora-modules planner-lora=/home/zbr/models/qwen3-30b-planner-lora
