#!/usr/bin/env bash
set -euo pipefail

# ==================== 配置区域 ====================
# CUDA设备
cuda_device=0,1,2,3

# 稀疏度列表（10% ~ 90%）
sparsity_ratios=(0.7)

# 模型路径
model="/groups/public_cluster/home/yh114/workdir/DSnoT/models/decapoda-research-llama-65B-hf"

# 梯度路径（仅 pruner-zero 和 TSP 需要）
gradient_path="/groups/public_cluster/home/yh114/workdir/Pruner-Zero/gradients/llama1/gradients_l2_decapoda-research-llama-65B-hf_128_0.pth"

# 剪枝方法列表
prune_methods=("magnitude" "wanda" "sparsegpt" "ria" "pruner-zero" "TSP")

# pruner-zero 和 TSP 的默认参数
default_Hyper_m=4
default_Lamda=0.08

# 总结果根目录
results_root="./pruning-time/llama1-65b"
log_file="${results_root}/experiment_log.txt"
time_summary_file="${results_root}/pruning_time_summary.csv"

# ==================== 跳过控制 ====================
SKIP_COMPLETED=true

# ==================== 准备工作 ====================
mkdir -p "$results_root"
mkdir -p ./out

# 初始化时间统计 CSV
if [ ! -f "$time_summary_file" ]; then
    echo "Prune_Method,Sparsity_Ratio,Pruning_Time_Seconds,Pruning_Time_Formatted,PPL,Actual_Sparsity,Status,Start_Time,End_Time" > "$time_summary_file"
fi

# ==================== 日志函数 ====================
log_message() {
    local message="$1"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $message" | tee -a "$log_file"
}

# ==================== 从日志文件提取指标 ====================
extract_metrics() {
    local exp_log="$1"

    local ppl="N/A"
    local actual_sparsity="N/A"

    if [ -f "$exp_log" ]; then
        ppl=$(grep "wikitext perplexity" "$exp_log" | tail -1 | grep -oP '\d+\.\d+' || echo "N/A")
        actual_sparsity=$(grep "sparsity sanity check" "$exp_log" | tail -1 | grep -oP '\d+\.\d+' || echo "N/A")
    fi

    echo "${actual_sparsity},${ppl}"
}

# ==================== 检查实验是否已完成 ====================
is_experiment_completed() {
    local method=$1
    local sparsity=$2

    if [ "$SKIP_COMPLETED" = false ]; then
        return 1
    fi

    # 检查 CSV 中是否已有该组合的成功记录
    if grep -q "^${method},${sparsity},.*,SUCCESS," "$time_summary_file" 2>/dev/null; then
        return 0
    fi

    return 1
}

# ==================== 构建命令参数 ====================
build_command() {
    local method=$1
    local sparsity=$2
    local output_dir=$3

    local cmd="python main.py"
    cmd+=" --model $model"
    cmd+=" --prune_method $method"
    cmd+=" --sparsity_ratio $sparsity"
    cmd+=" --sparsity_type unstructured"
    cmd+=" --offline"
    cmd+=" --local_datasets_path /groups/public_cluster/home/yh114/workdir/Pruner-Zero/data_hf"
    cmd+=" --save $output_dir"

    # pruner-zero 和 TSP 需要额外参数
    if [[ "$method" == "pruner-zero" || "$method" == "TSP" ]]; then
        cmd+=" --gradient_path $gradient_path"
        cmd+=" --json_tree data/best_tree.json"
        cmd+=" --Hyper_m $default_Hyper_m"
        cmd+=" --Lamda $default_Lamda"
    fi

    echo "$cmd"
}

# ==================== 主实验循环 ====================
log_message "========================================="
log_message "开始 LLaMA-1 65B 剪枝方法时间基准测试"
log_message "模型: ${model}"
log_message "剪枝方法: ${prune_methods[*]}"
log_message "稀疏度列表: ${sparsity_ratios[*]}"
log_message "跳过已完成实验: ${SKIP_COMPLETED}"
total_experiments=$((${#sparsity_ratios[@]} * ${#prune_methods[@]}))
log_message "总实验数: ${total_experiments}"
log_message "========================================="

experiment_count=0
skipped_count=0

for method in "${prune_methods[@]}"; do
    method_dir="${results_root}/${method}"
    mkdir -p "$method_dir"

    log_message ""
    log_message "================================================"
    log_message "当前剪枝方法: ${method}"
    log_message "================================================"

    for sparsity_ratio in "${sparsity_ratios[@]}"; do
        experiment_count=$((experiment_count + 1))

        output_dir="out/llama1_65b/unstructured/${method}/s${sparsity_ratio}"
        mkdir -p "$output_dir"

        exp_log="${method_dir}/exp_s${sparsity_ratio}.log"

        # 检查是否已完成
        if is_experiment_completed "$method" "$sparsity_ratio"; then
            skipped_count=$((skipped_count + 1))
            log_message "----------------------------------------"
            log_message "实验 ${experiment_count}/${total_experiments} [SKIPPED]"
            log_message "方法: ${method}, 稀疏度: ${sparsity_ratio}"
            continue
        fi

        log_message "----------------------------------------"
        log_message "实验 ${experiment_count}/${total_experiments} [RUNNING]"
        log_message "方法: ${method}, 稀疏度: ${sparsity_ratio}"
        log_message "输出目录: ${output_dir}"

        start_time=$(date '+%Y-%m-%d %H:%M:%S')
        start_timestamp=$(date +%s)

        # 构建并执行命令
        cmd=$(build_command "$method" "$sparsity_ratio" "$output_dir")
        log_message "执行命令: $cmd"

        status="RUNNING"
        if CUDA_VISIBLE_DEVICES=$cuda_device \
            bash -c "$cmd" \
            2>&1 | tee "$exp_log"; then
            status="SUCCESS"
            log_message "✓ 实验成功完成"
        else
            status="FAILED"
            log_message "✗ 实验失败,请查看日志: ${exp_log}"
        fi

        end_time=$(date '+%Y-%m-%d %H:%M:%S')
        end_timestamp=$(date +%s)
        duration=$((end_timestamp - start_timestamp))
        duration_formatted=$(printf '%02d:%02d:%02d' $((duration/3600)) $((duration%3600/60)) $((duration%60)))

        # 提取指标
        metrics=$(extract_metrics "$exp_log")

        # 写入时间统计
        echo "${method},${sparsity_ratio},${duration},${duration_formatted},${metrics},${status},${start_time},${end_time}" >> "$time_summary_file"

        log_message "剪枝耗时: ${duration_formatted} (${duration} 秒)"
        log_message "PPL 和稀疏度: ${metrics}"

        sleep 2
    done
done

# ==================== 生成统计报告 ====================
log_message ""
log_message "========================================="
log_message "所有实验完成!"
log_message "总实验数: ${total_experiments}"
log_message "已运行: $((experiment_count - skipped_count))"
log_message "已跳过: ${skipped_count}"
log_message "========================================="

# 生成方法平均时间统计
avg_time_file="${results_root}/average_time_by_method.csv"
log_message ""
log_message "生成各方法平均时间统计..."
echo "Prune_Method,Avg_Time_Seconds,Min_Time_Seconds,Max_Time_Seconds,Total_Experiments" > "$avg_time_file"

for method in "${prune_methods[@]}"; do
    # 从 CSV 中提取该方法的所有成功实验的时间
    times=$(grep "^${method}," "$time_summary_file" | grep ",SUCCESS," | cut -d',' -f3)

    if [ -n "$times" ]; then
        count=$(echo "$times" | wc -l)
        total=0
        min=999999
        max=0

        while read -r t; do
            if [ -n "$t" ] && [ "$t" != "Pruning_Time_Seconds" ]; then
                total=$((total + t))
                if [ "$t" -lt "$min" ]; then min=$t; fi
                if [ "$t" -gt "$max" ]; then max=$t; fi
            fi
        done <<< "$times"

        if [ "$count" -gt 0 ]; then
            avg=$((total / count))
            echo "${method},${avg},${min},${max},${count}" >> "$avg_time_file"
        fi
    fi
done

# 显示结果
log_message ""
log_message "========================================="
log_message "剪枝时间统计汇总"
log_message "========================================="

if [ -f "$time_summary_file" ]; then
    log_message ""
    log_message "详细时间记录 (前30行):"
    column -t -s',' "$time_summary_file" | head -30 | tee -a "$log_file"
fi

if [ -f "$avg_time_file" ]; then
    log_message ""
    log_message "各方法平均时间统计:"
    column -t -s',' "$avg_time_file" | tee -a "$log_file"
fi

log_message ""
log_message "========================================="
log_message "结果文件位置:"
log_message "  详细时间记录: ${time_summary_file}"
log_message "  平均时间统计: ${avg_time_file}"
log_message "  实验日志: ${log_file}"
log_message "========================================="
log_message "剪枝时间基准测试完成!"
log_message "========================================="