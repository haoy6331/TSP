#!/usr/bin/env bash
set -euo pipefail

# ==================== 配置区域 ====================
# CUDA设备
cuda_device=2

# 稀疏度列表（只需要 50%, 60%, 70%）
sparsity_ratios=(0.5 0.6 0.7)

# 模型路径
model="/groups/public_cluster/home/yh114/workdir/DSnoT/models/Vicuna-7B"

# 梯度路径（仅用于 pruner-zero）
gradient_path="/groups/public_cluster/home/yh114/workdir/Pruner-Zero/gradients/llama2/gradients_l2_Vicuna-7B_128_0.pth"

# 剪枝方法列表
prune_methods=("wanda" "sparsegpt" "magnitude" "pruner-zero" "ria")

# 总结果根目录
results_root="./vicuna-7b-experiment_results"
log_file="${results_root}/experiment_log.txt"
summary_file="${results_root}/results_summary.csv"

# ==================== 跳过控制 ====================
SKIP_COMPLETED=true
CHECK_METHOD="all"

# ==================== 准备工作 ====================
mkdir -p "$results_root"
mkdir -p ./out

# 初始化总体 summary CSV
if [ ! -f "$summary_file" ]; then
    echo "Prune_Method,Sparsity_Ratio,Output_Dir,Status,Start_Time,End_Time,Duration,Notes" > "$summary_file"
fi

# ==================== 日志函数 ====================
log_message() {
    local message="$1"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $message" | tee -a "$log_file"
}

# ==================== 从日志文件提取指标（只要 PPL） ====================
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
    local sparsity_ratio=$2
    local output_dir=$3

    if [ "$SKIP_COMPLETED" = false ]; then
        return 1
    fi

    local completed=false

    case "$CHECK_METHOD" in
        "output_dir")
            if [ -d "$output_dir" ] && [ -n "$(ls -A "$output_dir" 2>/dev/null)" ]; then
                completed=true
            fi
            ;;
        "log_file")
            if compgen -G "${output_dir}/*.log" > /dev/null; then
                completed=true
            fi
            ;;
        "csv_success")
            if grep -q "^${method},${sparsity_ratio},.*,SUCCESS," "$summary_file" 2>/dev/null; then
                completed=true
            fi
            ;;
        "all")
            if [ -d "$output_dir" ] && [ -n "$(ls -A "$output_dir" 2>/dev/null)" ]; then
                if grep -q "^${method},${sparsity_ratio}," "$summary_file" 2>/dev/null; then
                    completed=true
                fi
            fi
            ;;
    esac

    if [ "$completed" = true ]; then
        return 0
    else
        return 1
    fi
}

# ==================== 运行单次实验 ====================
run_experiment() {
    local method=$1
    local sparsity_ratio=$2
    local output_dir=$3
    local exp_log=$4

    local cmd="CUDA_VISIBLE_DEVICES=$cuda_device python main.py \
        --model $model \
        --prune_method $method \
        --sparsity_ratio $sparsity_ratio \
        --offline \
        --local_datasets_path /groups/public_cluster/home/yh114/workdir/Pruner-Zero/data_hf \
        --sparsity_type unstructured \
        --save $output_dir"

    # pruner-zero 需要额外的 gradient_path 和 json_tree 参数
    if [ "$method" = "pruner-zero" ]; then
        cmd="$cmd --gradient_path $gradient_path \
            --json_tree data/pruner-zero_tree.json"
    fi

    if eval "$cmd" 2>&1 | tee "$exp_log"; then
        return 0
    else
        return 1
    fi
}

# ==================== 计算总实验数 ====================
total_experiments=$((${#prune_methods[@]} * ${#sparsity_ratios[@]}))

# ==================== 主实验循环 ====================
log_message "========================================="
log_message "开始 Vicuna-7B 多方法剪枝实验（只测试 PPL）"
log_message "模型: ${model}"
log_message "梯度 (pruner-zero): ${gradient_path}"
log_message "剪枝方法: ${prune_methods[*]}"
log_message "Sparsity 候选值: ${sparsity_ratios[*]}"
log_message "跳过已完成实验: ${SKIP_COMPLETED}"
log_message "检查方式: ${CHECK_METHOD}"
log_message "总实验数: ${total_experiments}"
log_message "========================================="

experiment_count=0
skipped_count=0

for method in "${prune_methods[@]}"; do
    log_message ""
    log_message "======== 当前剪枝方法: ${method} ========"

    method_results_dir="${results_root}/${method}"
    mkdir -p "$method_results_dir"

    # 每个方法一个汇总的 metrics 文件
    metrics_file="${method_results_dir}/ppl_results.csv"
    if [ ! -f "$metrics_file" ]; then
        echo "Prune_Method,Sparsity_Ratio,Actual_Sparsity,PPL,Status" > "$metrics_file"
    fi

    for sparsity_ratio in "${sparsity_ratios[@]}"; do
        experiment_count=$((experiment_count + 1))

        output_dir="out/vicuna_7b/unstructured/${method}/s${sparsity_ratio}"
        mkdir -p "$output_dir"
        exp_log="${method_results_dir}/exp_s${sparsity_ratio}.log"

        # 检查是否已完成
        if is_experiment_completed "$method" "$sparsity_ratio" "$output_dir"; then
            skipped_count=$((skipped_count + 1))
            log_message "----------------------------------------"
            log_message "实验 ${experiment_count}/${total_experiments} [SKIPPED]"
            log_message "参数: Method=${method}, Sparsity=${sparsity_ratio}"

            if ! grep -q "^${method},${sparsity_ratio}," "$metrics_file" 2>/dev/null; then
                metrics=$(extract_metrics "$exp_log" || echo "N/A,N/A")
                echo "${method},${sparsity_ratio},${metrics},SKIPPED" >> "$metrics_file"
            fi
            continue
        fi

        log_message "----------------------------------------"
        log_message "实验 ${experiment_count}/${total_experiments} [RUNNING]"
        log_message "参数: Method=${method}, Sparsity=${sparsity_ratio}"
        log_message "输出目录: ${output_dir}"

        start_time=$(date '+%Y-%m-%d %H:%M:%S')
        start_timestamp=$(date +%s)

        if run_experiment "$method" "$sparsity_ratio" "$output_dir" "$exp_log"; then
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

        # 写入总 summary
        echo "${method},${sparsity_ratio},${output_dir},${status},${start_time},${end_time},${duration_formatted}," >> "$summary_file"

        # 写入方法专属 metrics
        metrics=$(extract_metrics "$exp_log")
        echo "${method},${sparsity_ratio},${metrics},${status}" >> "$metrics_file"
        log_message "耗时: ${duration_formatted}"

        sleep 2
    done
done

# ==================== 结果汇总 ====================
log_message "========================================="
log_message "所有实验循环完成!"
log_message "总实验数: ${total_experiments}"
log_message "已运行: $((experiment_count - skipped_count))"
log_message "已跳过: ${skipped_count}"
log_message "Results root: ${results_root}"
log_message "Summary file: ${summary_file}"
log_message "========================================="

if [ -f "$summary_file" ]; then
    log_message ""
    log_message "实验结果摘要:"
    column -t -s',' "$summary_file" | tee -a "$log_file"
fi

for method in "${prune_methods[@]}"; do
    metrics_file="${results_root}/${method}/ppl_results.csv"
    if [ -f "$metrics_file" ]; then
        log_message ""
        log_message "Method=${method} 的 PPL 结果:"
        column -t -s',' "$metrics_file" | tee -a "$log_file"
    fi
done

log_message "========================================="
log_message "Vicuna-7B 多方法实验脚本执行完毕!"
log_message "========================================="