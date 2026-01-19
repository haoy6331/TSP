#!/usr/bin/env bash
set -euo pipefail

# ==================== 配置区域 ====================
# CUDA设备
cuda_device=2

# 稀疏度比例
sparsity_ratio=0.7

# 模型路径
model="/groups/public_cluster/home/yh114/share/yh114/Llama-2-13b/Llama-2-13b-hf"
gradient_path="/groups/public_cluster/home/yh114/workdir/Pruner-Zero/gradients/llama2/gradients_aggregrate_norm_l2_model_Llama-2-13b-hf_128_0.pth"

# 定义要尝试的参数值
Hyper_m_values=(3 4 5 6)
Lamda_values=(0.05 0.06 0.07 0.08 0.09 0.10 0.11 0.12 0.13 0.14 0.15 0.16 0.17 0.18 0.19 0.20)

# 结果保存目录
results_dir="./2-13b-experiment_results/0.7"
log_file="${results_dir}/(0.7)2-13b-experiment_log.txt"
summary_file="${results_dir}/(0.7)2-13b-results_summary.csv"

# ==================== 跳过控制 ====================
# 设置为 true 跳过已完成的实验,false 重新运行所有实验
SKIP_COMPLETED=true

# 检查实验完成的方式:
# "output_dir" - 检查输出目录是否存在
# "log_file" - 检查实验日志文件是否存在
# "csv_success" - 检查CSV中是否有成功记录
# "all" - 同时检查输出目录和CSV记录
CHECK_METHOD="all"

# ==================== 准备工作 ====================
mkdir -p "$results_dir"
mkdir -p ./out

# 初始化CSV文件
if [ ! -f "$summary_file" ]; then
    echo "Hyper_m,Lamda,Sparsity_Ratio,Output_Dir,Status,Start_Time,End_Time,Duration,Notes" > "$summary_file"
fi

# ==================== 日志函数 ====================
log_message() {
    local message="$1"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $message" | tee -a "$log_file"
}

# ==================== 检查实验是否已完成 ====================
is_experiment_completed() {
    local hyper_m=$1
    local lamda=$2
    local output_dir=$3

    if [ "$SKIP_COMPLETED" = false ]; then
        return 1  # 不跳过,返回未完成
    fi

    local completed=false

    case "$CHECK_METHOD" in
        "output_dir")
            # 检查输出目录是否存在且非空
            if [ -d "$output_dir" ] && [ -n "$(ls -A "$output_dir" 2>/dev/null)" ]; then
                completed=true
            fi
            ;;
        "log_file")
            # 检查日志文件是否存在
            local exp_name="m${hyper_m}_l${lamda}"
            local exp_log="${results_dir}/exp_${exp_name}.log"
            if [ -f "$exp_log" ]; then
                completed=true
            fi
            ;;
        "csv_success")
            # 检查CSV中是否有该参数组合的成功记录
            if grep -q "^${hyper_m},${lamda},.*,SUCCESS," "$summary_file" 2>/dev/null; then
                completed=true
            fi
            ;;
        "all")
            # 同时检查输出目录和CSV记录
            if [ -d "$output_dir" ] && [ -n "$(ls -A "$output_dir" 2>/dev/null)" ]; then
                if grep -q "^${hyper_m},${lamda}," "$summary_file" 2>/dev/null; then
                    completed=true
                fi
            fi
            ;;
    esac

    if [ "$completed" = true ]; then
        return 0  # 已完成
    else
        return 1  # 未完成
    fi
}

# ==================== 主实验循环 ====================
log_message "========================================="
log_message "开始参数搜索实验"
log_message "Hyper_m 候选值: ${Hyper_m_values[*]}"
log_message "Lamda 候选值: ${Lamda_values[*]}"
log_message "跳过已完成实验: ${SKIP_COMPLETED}"
log_message "检查方式: ${CHECK_METHOD}"
log_message "总实验数: $((${#Hyper_m_values[@]} * ${#Lamda_values[@]}))"
log_message "========================================="

experiment_count=0
skipped_count=0
total_experiments=$((${#Hyper_m_values[@]} * ${#Lamda_values[@]}))

for hyper_m in "${Hyper_m_values[@]}"; do
    for lamda in "${Lamda_values[@]}"; do
        experiment_count=$((experiment_count + 1))

        # 创建实验特定的输出目录
        exp_name="m${hyper_m}_l${lamda}"
        output_dir="out/llama2_13b/unstructured/TSP/${exp_name}"
        exp_log="${results_dir}/exp_${exp_name}.log"

        # 检查实验是否已完成
        if is_experiment_completed "$hyper_m" "$lamda" "$output_dir"; then
            skipped_count=$((skipped_count + 1))
            log_message "----------------------------------------"
            log_message "实验 ${experiment_count}/${total_experiments} [SKIPPED]"
            log_message "参数: Hyper_m=${hyper_m}, Lamda=${lamda}"
            log_message "原因: 实验已完成,跳过执行"
            log_message "输出目录: ${output_dir}"
            continue
        fi

        log_message "----------------------------------------"
        log_message "实验 ${experiment_count}/${total_experiments} [RUNNING]"
        log_message "参数: Hyper_m=${hyper_m}, Lamda=${lamda}"
        log_message "输出目录: ${output_dir}"

        # 记录开始时间
        start_time=$(date '+%Y-%m-%d %H:%M:%S')
        start_timestamp=$(date +%s)

        # 运行实验
        status="RUNNING"
        if CUDA_VISIBLE_DEVICES=$cuda_device \
            python main.py \
                --model "$model" \
                --gradient_path "$gradient_path" \
                --json_tree "data/best_tree.json" \
                --prune_method TSP \
                --sparsity_ratio "$sparsity_ratio" \
                --Hyper_m "$hyper_m" \
                --Lamda "$lamda" \
                --eval_zero_shot \
                --offline \
                --local_datasets_path /groups/public_cluster/home/yh114/workdir/Pruner-Zero/data_hf \
                --sparsity_type unstructured \
                --save "$output_dir" \
            2>&1 | tee "$exp_log"; then
            status="SUCCESS"
            log_message "✓ 实验成功完成"
        else
            status="FAILED"
            log_message "✗ 实验失败,请查看日志: ${exp_log}"
        fi

        # 记录结束时间和持续时间
        end_time=$(date '+%Y-%m-%d %H:%M:%S')
        end_timestamp=$(date +%s)
        duration=$((end_timestamp - start_timestamp))
        duration_formatted=$(printf '%02d:%02d:%02d' $((duration/3600)) $((duration%3600/60)) $((duration%60)))

        # 保存结果到CSV
        echo "${hyper_m},${lamda},${sparsity_ratio},${output_dir},${status},${start_time},${end_time},${duration_formatted}," >> "$summary_file"

        log_message "耗时: ${duration_formatted}"

        # 可选:添加短暂延迟以防止系统过载
        sleep 2
    done
done

log_message "========================================="
log_message "所有实验完成!"
log_message "总实验数: ${total_experiments}"
log_message "已运行: $((experiment_count - skipped_count))"
log_message "已跳过: ${skipped_count}"
log_message "结果摘要保存在: ${summary_file}"
log_message "详细日志保存在: ${log_file}"
log_message "========================================="

# 显示结果摘要
if [ -f "$summary_file" ]; then
    log_message ""
    log_message "实验结果摘要:"
    column -t -s',' "$summary_file" | tee -a "$log_file"
fi