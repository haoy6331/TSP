#!/usr/bin/env bash
set -euo pipefail

# ==================== 配置区域 ====================
# CUDA设备
cuda_device=2,3

# 稀疏度比例（支持多个）
sparsity_ratios=(0.6 0.7)

# 模型路径
model="/groups/public_cluster/home/yh114/workdir/DSnoT/models/decapoda-research-llama-30B-hf"
gradient_path="/groups/public_cluster/home/yh114/workdir/Pruner-Zero/gradients/llama1/gradients_l2_decapoda-research-llama-30B-hf_128_0.pth"

# 定义要尝试的剪枝方法
prune_methods=(magnitude wanda sparsegpt)

# 结果保存目录
results_dir="./30b-method_comparison"
log_file="${results_dir}/30b-method_comparison_log.txt"
summary_file="${results_dir}/30b-methods_summary.csv"

# 断点续传选项：设置为 true 则跳过已完成的实验，false 则强制重跑所有
RESUME_MODE=true

# ==================== 准备工作 ====================
mkdir -p "$results_dir"
mkdir -p ./out

# 初始化CSV文件
if [ ! -f "$summary_file" ]; then
    echo "Prune_Method,Sparsity_Ratio,Output_Dir,Status,Start_Time,End_Time,Duration,Notes" > "$summary_file"
fi

# ==================== 日志函数 ====================
log_message() {
    local message="$1"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $message" | tee -a "$log_file"
}

# ==================== 检查实验是否已完成 ====================
is_experiment_completed() {
    local method="$1"
    local sparsity="$2"
    local output_dir="$3"

    # 方法1: 检查CSV记录中是否有SUCCESS状态
    if [ -f "$summary_file" ]; then
        if grep -q "^${method},${sparsity},${output_dir},SUCCESS," "$summary_file"; then
            return 0  # 已完成
        fi
    fi

    # 方法2: 检查输出目录是否存在完成标记文件
    if [ -f "${output_dir}/.completed" ]; then
        return 0  # 已完成
    fi

    return 1  # 未完成
}

# ==================== 创建完成标记 ====================
mark_experiment_completed() {
    local output_dir="$1"
    mkdir -p "$output_dir"
    touch "${output_dir}/.completed"
    echo "Experiment completed at $(date '+%Y-%m-%d %H:%M:%S')" > "${output_dir}/.completed"
}

# ==================== 参数验证 ====================
log_message "========================================="
log_message "验证实验配置..."

# 检查模型路径
if [ ! -d "$model" ]; then
    log_message "❌ 错误: 模型路径不存在: $model"
    exit 1
fi

# 检查梯度文件
if [ ! -f "$gradient_path" ]; then
    log_message "❌ 错误: 梯度文件不存在: $gradient_path"
    exit 1
fi

log_message "✓ 配置验证通过"

# ==================== 主实验循环 ====================
log_message "========================================="
log_message "开始剪枝方法对比实验"
log_message "剪枝方法: ${prune_methods[*]}"
log_message "稀疏度: ${sparsity_ratios[*]}"
log_message "断点续传模式: ${RESUME_MODE}"
log_message "总实验数: $((${#prune_methods[@]} * ${#sparsity_ratios[@]}))"
log_message "========================================="

experiment_count=0
skipped_count=0
success_count=0
failed_count=0
total_experiments=$((${#prune_methods[@]} * ${#sparsity_ratios[@]}))

for sparsity_ratio in "${sparsity_ratios[@]}"; do
    for prune_method in "${prune_methods[@]}"; do
        experiment_count=$((experiment_count + 1))

        # 创建实验特定的输出目录
        output_dir="out/llama1_30b/unstructured/${prune_method}/sparsity_${sparsity_ratio}"
        exp_log="${results_dir}/exp_${prune_method}_${sparsity_ratio}.log"

        log_message "----------------------------------------"
        log_message "实验 ${experiment_count}/${total_experiments}"
        log_message "剪枝方法: ${prune_method}"
        log_message "稀疏度: ${sparsity_ratio}"
        log_message "输出目录: ${output_dir}"

        # 断点续传检查
        if [ "$RESUME_MODE" = true ] && is_experiment_completed "$prune_method" "$sparsity_ratio" "$output_dir"; then
            log_message "⊙ 实验已完成，跳过..."
            skipped_count=$((skipped_count + 1))
            continue
        fi

        # 记录开始时间
        start_time=$(date '+%Y-%m-%d %H:%M:%S')
        start_timestamp=$(date +%s)

        # 运行实验
        status="RUNNING"
        notes=""

        if CUDA_VISIBLE_DEVICES=$cuda_device \
            python main.py \
                --model "$model" \
                --gradient_path "$gradient_path" \
                --json_tree "data/best_tree.json" \
                --prune_method "$prune_method" \
                --sparsity_ratio "$sparsity_ratio" \
                --eval_zero_shot \
                --offline \
                --local_datasets_path /groups/public_cluster/home/yh114/workdir/Pruner-Zero/data_hf \
                --sparsity_type unstructured \
                --save "$output_dir" \
            2>&1 | tee "$exp_log"; then
            status="SUCCESS"
            success_count=$((success_count + 1))
            mark_experiment_completed "$output_dir"
            log_message "✓ 实验成功完成"
        else
            status="FAILED"
            failed_count=$((failed_count + 1))
            notes="Check log: ${exp_log}"
            log_message "✗ 实验失败，请查看日志: ${exp_log}"
        fi

        # 记录结束时间和持续时间
        end_time=$(date '+%Y-%m-%d %H:%M:%S')
        end_timestamp=$(date +%s)
        duration=$((end_timestamp - start_timestamp))
        duration_formatted=$(printf '%02d:%02d:%02d' $((duration/3600)) $((duration%3600/60)) $((duration%60)))

        # 保存结果到CSV（覆盖旧记录或追加新记录）
        # 先删除可能存在的旧记录
        if [ -f "$summary_file" ]; then
            grep -v "^${prune_method},${sparsity_ratio},${output_dir}," "$summary_file" > "${summary_file}.tmp" || true
            mv "${summary_file}.tmp" "$summary_file"
        fi

        echo "${prune_method},${sparsity_ratio},${output_dir},${status},${start_time},${end_time},${duration_formatted},${notes}" >> "$summary_file"

        log_message "耗时: ${duration_formatted}"

        # 短暂延迟
        sleep 2
    done
done

log_message "========================================="
log_message "所有实验完成！"
log_message "总实验数: ${total_experiments}"
log_message "成功: ${success_count}"
log_message "失败: ${failed_count}"
log_message "跳过: ${skipped_count}"
log_message "结果摘要保存在: ${summary_file}"
log_message "详细日志保存在: ${log_file}"
log_message "========================================="

# 显示结果摘要
log_message ""
log_message "实验结果摘要:"
if command -v column &> /dev/null; then
    column -t -s',' "$summary_file" | tee -a "$log_file"
else
    cat "$summary_file" | tee -a "$log_file"
fi

# 生成按方法分组的统计
log_message ""
log_message "按剪枝方法分组的结果:"
for method in "${prune_methods[@]}"; do
    method_success=$(grep "^${method}," "$summary_file" | grep -c "SUCCESS" || echo "0")
    method_total=$(grep -c "^${method}," "$summary_file" || echo "0")
    log_message "  ${method}: ${method_success}/${method_total} 成功"
done