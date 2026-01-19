#!/usr/bin/env bash
set -euo pipefail

cuda_device=${1:?}
sparsity_ratio=${2:?}

model="/groups/public_cluster/home/yh114/workdir/DSnoT/models/Llama-3-8B-Instruct"
gradient_path="/groups/public_cluster/home/yh114/workdir/Pruner-Zero/gradients/llama2/gradients_aggregrate_norm_l2_model_Llama-2-7b-hf_128_0.pth"

mkdir -p ./out

CUDA_VISIBLE_DEVICES=$cuda_device \
python main.py \
  --model "$model" \
  --gradient_path "$gradient_path" \
  --prune_method magnitude \
  --sparsity_ratio "$sparsity_ratio" \
  --Hyper_m 5 \
  --Lamda 0.08 \
  --eval_zero_shot \
  --offline \
  --local_datasets_path /groups/public_cluster/home/yh114/workdir/Pruner-Zero/data_hf \
  --sparsity_type unstructured