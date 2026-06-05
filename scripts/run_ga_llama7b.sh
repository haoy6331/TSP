#!/bin/bash

# Pruner-Zero 遗传算法搜索脚本
# 用于LLaMA-7B模型的符号剪枝指标搜索

# 设置环境变量
export CUDA_VISIBLE_DEVICES=0  # 使用GPU 0
export PYTHONPATH=/home/yh114/workdir/Pruner-Zero:$PYTHONPATH

# 基础路径
BASE_DIR="/home/yh114/workdir/Pruner-Zero"
MODEL_PATH="/home/yh114/workdir/DSnoT/models/decapoda-research-llama-7B-hf"

# 创建必要的目录
echo "创建必要的目录..."
mkdir -p ${BASE_DIR}/logs
mkdir -p ${BASE_DIR}/results/ga_search
mkdir -p ${BASE_DIR}/checkpoints

# 激活conda环境（如果需要）
echo "激活conda环境..."
source activate pruner_zero

# 进入项目目录
cd ${BASE_DIR}

# 设置实验参数
EXPERIMENT_NAME="ga_llama7b_$(date +%Y%m%d_%H%M%S)"
POPULATION_SIZE=50
MAX_ITERATIONS=300
SPARSITY_RATIO=0.5
CALIBRATION_SAMPLES=128
SEED=42

echo "================================"
echo "Pruner-Zero 遗传算法搜索"
echo "================================"
echo "实验名称: ${EXPERIMENT_NAME}"
echo "模型路径: ${MODEL_PATH}"
echo "种群大小: ${POPULATION_SIZE}"
echo "最大迭代: ${MAX_ITERATIONS}"
echo "剪枝比例: ${SPARSITY_RATIO}"
echo "校准样本: ${CALIBRATION_SAMPLES}"
echo "================================"

# 运行遗传算法搜索
python experiments/run_ga_search.py \
    --experiment-name ${EXPERIMENT_NAME} \
    --model-path ${MODEL_PATH} \
    --population-size ${POPULATION_SIZE} \
    --max-iterations ${MAX_ITERATIONS} \
    --sparsity-ratio ${SPARSITY_RATIO} \
    --calibration-samples ${CALIBRATION_SAMPLES} \
    --seed ${SEED} \
    --device cuda \
    2>&1 | tee logs/${EXPERIMENT_NAME}.log

# 检查运行状态
if [ $? -eq 0 ]; then
    echo "================================"
    echo "实验成功完成！"
    echo "结果保存在: results/ga_search/${EXPERIMENT_NAME}"
    echo "日志文件: logs/${EXPERIMENT_NAME}.log"
    echo "================================"
else
    echo "================================"
    echo "实验运行失败！"
    echo "请检查日志文件: logs/${EXPERIMENT_NAME}.log"
    echo "================================"
    exit 1
fi