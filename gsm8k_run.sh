#!/usr/bin/env bash
set -euo pipefail

# ==================== 配置区域 ====================
cuda_device=3
sparsity_ratio=0
model="/groups/public_cluster/home/yh114/workdir/DSnoT/models/Llama-2-13b-hf"
gradient_path="/groups/public_cluster/home/yh114/workdir/Pruner-Zero/gradients/llama2/gradients_aggregrate_norm_l2_model_Llama-2-13b-hf_128_0.pth"
local_datasets_path="/groups/public_cluster/home/yh114/workdir/Pruner-Zero/data_hf"
gsm8k_fewshot=8
results_dir="./results/gsm8k"

# 要运行的方法（可以注释掉不需要的）
methods=(
    "magnitude"
#    "sparsegpt"
#    "wanda"
#    "ria"
#    "pruner-zero"
#    "TSP"
)

# TSP 参数搜索
Hyper_m_values=(3)
Lamda_values=(0.02 0.04 0.06 0.08 0.12)

# ==================== 开始实验 ====================
mkdir -p "$results_dir"

for method in "${methods[@]}"; do
    echo ""
    echo "========== ${method} =========="

    if [ "$method" == "dense" ]; then
        CUDA_VISIBLE_DEVICES=$cuda_device python main.py \
            --model $model \
            --sparsity_ratio 0 \
            --save ${results_dir}/dense \
            --eval_gsm8k --gsm8k_fewshot $gsm8k_fewshot \
            --offline --local_datasets_path $local_datasets_path

    elif [ "$method" == "pruner-zero" ]; then
        CUDA_VISIBLE_DEVICES=$cuda_device python main.py \
            --model $model \
            --gradient_path $gradient_path \
            --prune_method pruner-zero \
            --sparsity_ratio $sparsity_ratio \
            --json_tree data/pruner-zero_tree.json \
            --save ${results_dir}/pruner-zero \
            --eval_gsm8k --gsm8k_fewshot $gsm8k_fewshot \
            --offline --local_datasets_path $local_datasets_path

    elif [ "$method" == "TSP" ]; then
        for hyper_m in "${Hyper_m_values[@]}"; do
            for lamda in "${Lamda_values[@]}"; do
                echo "--- Hyper_m=${hyper_m}, Lamda=${lamda} ---"
                CUDA_VISIBLE_DEVICES=$cuda_device python main.py \
                    --model $model \
                    --gradient_path $gradient_path \
                    --prune_method TSP \
                    --sparsity_ratio $sparsity_ratio \
                    --json_tree data/best_tree.json \
                    --Hyper_m $hyper_m \
                    --Lamda $lamda \
                    --save ${results_dir}/TSP/m${hyper_m}_l${lamda} \
                    --eval_gsm8k --gsm8k_fewshot $gsm8k_fewshot \
                    --offline --local_datasets_path $local_datasets_path
            done
        done

    else
        # magnitude, sparsegpt, wanda
        CUDA_VISIBLE_DEVICES=$cuda_device python main.py \
            --model $model \
            --prune_method $method \
            --sparsity_ratio $sparsity_ratio \
            --save ${results_dir}/${method} \
            --eval_gsm8k --gsm8k_fewshot $gsm8k_fewshot \
            --offline --local_datasets_path $local_datasets_path
    fi
done

echo ""
echo "========== 完成 =========="