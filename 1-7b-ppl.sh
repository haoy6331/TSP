#!/usr/bin/env bash
set -euo pipefail

# ==================== 配置区域 ====================
# CUDA设备
cuda_device=0,2,3

# 稀疏度列表（10% ~ 90%）
sparsity_ratios=(0.5)

# 模型路径
model="/groups/public_cluster/home/yh114/workdir/DSnoT/models/decapoda-research-llama-7B-hf"

# 梯度路径
gradient_path="/groups/public_cluster/home/yh114/workdir/Pruner-Zero/gradients/llama1/gradients_aggregrate_norm_l2_model_decapoda-research-llama-7B-hf_128_0.pth"

# 需要搜索的参数
Hyper_m_values=(1)
Lamda_values=(0)

# 总结果根目录
results_root="./llama1-7b-experiment_results"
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
    echo "Hyper_m,Lamda,Sparsity_Ratio,Output_Dir,Status,Start_Time,End_Time,Duration,Notes" > "$summary_file"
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
    local hyper_m=$1
    local lamda=$2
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
            if grep -q "^${hyper_m},${lamda},.*,SUCCESS," "$summary_file" 2>/dev/null; then
                completed=true
            fi
            ;;
        "all")
            if [ -d "$output_dir" ] && [ -n "$(ls -A "$output_dir" 2>/dev/null)" ]; then
                if grep -q "^${hyper_m},${lamda}," "$summary_file" 2>/dev/null; then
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

# ==================== 主实验循环 ====================
log_message "========================================="
log_message "开始 LLaMA-1 7B 参数搜索实验（只测试 PPL）"
log_message "模型: ${model}"
log_message "梯度: ${gradient_path}"
log_message "Sparsity 候选值: ${sparsity_ratios[*]}"
log_message "Hyper_m 候选值: ${Hyper_m_values[*]}"
log_message "Lamda 候选值: ${Lamda_values[*]}"
log_message "跳过已完成实验: ${SKIP_COMPLETED}"
log_message "检查方式: ${CHECK_METHOD}"
total_experiments=$((${#sparsity_ratios[@]} * ${#Hyper_m_values[@]} * ${#Lamda_values[@]}))
log_message "总实验数: ${total_experiments}"
log_message "========================================="

experiment_count=0
skipped_count=0

for sparsity_ratio in "${sparsity_ratios[@]}"; do
    results_dir="${results_root}/sparsity_${sparsity_ratio}"
    mkdir -p "$results_dir"

    metrics_file="${results_dir}/ppl_results.csv"
    if [ ! -f "$metrics_file" ]; then
        echo "Hyper_m,Lamda,Sparsity_Ratio,Actual_Sparsity,PPL,Status" > "$metrics_file"
    fi

    log_message ">>>> 当前稀疏度: ${sparsity_ratio}"
    log_message "结果目录: ${results_dir}"
    log_message "PPL 表格: ${metrics_file}"

    for hyper_m in "${Hyper_m_values[@]}"; do
        for lamda in "${Lamda_values[@]}"; do
            experiment_count=$((experiment_count + 1))

            exp_name="m${hyper_m}_l${lamda}"
            output_dir="out/llama1_7b/unstructured/TSP/s${sparsity_ratio}/${exp_name}"
            mkdir -p "$output_dir"

            exp_log="${results_dir}/exp_${exp_name}.log"

            # 检查是否已完成
            if is_experiment_completed "$hyper_m" "$lamda" "$output_dir"; then
                skipped_count=$((skipped_count + 1))
                log_message "----------------------------------------"
                log_message "实验 ${experiment_count}/${total_experiments} [SKIPPED]"
                log_message "参数: Sparsity=${sparsity_ratio}, Hyper_m=${hyper_m}, Lamda=${lamda}"
                log_message "输出目录: ${output_dir}"

                if ! grep -q "^${hyper_m},${lamda},${sparsity_ratio}," "$metrics_file" 2>/dev/null; then
                    log_message "尝试从已有日志中提取 PPL..."
                    metrics=$(extract_metrics "$exp_log" || echo "N/A,N/A")
                    echo "${hyper_m},${lamda},${sparsity_ratio},${metrics},SKIPPED" >> "$metrics_file"
                fi

                continue
            fi

            log_message "----------------------------------------"
            log_message "实验 ${experiment_count}/${total_experiments} [RUNNING]"
            log_message "参数: Sparsity=${sparsity_ratio}, Hyper_m=${hyper_m}, Lamda=${lamda}"
            log_message "输出目录: ${output_dir}"

            start_time=$(date '+%Y-%m-%d %H:%M:%S')
            start_timestamp=$(date +%s)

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

            end_time=$(date '+%Y-%m-%d %H:%M:%S')
            end_timestamp=$(date +%s)
            duration=$((end_timestamp - start_timestamp))
            duration_formatted=$(printf '%02d:%02d:%02d' $((duration/3600)) $((duration%3600/60)) $((duration%60)))

            echo "${hyper_m},${lamda},${sparsity_ratio},${output_dir},${status},${start_time},${end_time},${duration_formatted}," >> "$summary_file"

            log_message "提取 PPL 并写入: ${metrics_file}"
            metrics=$(extract_metrics "$exp_log")
            echo "${hyper_m},${lamda},${sparsity_ratio},${metrics},${status}" >> "$metrics_file"
            log_message "耗时: ${duration_formatted}"

            sleep 2
        done
    done
done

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
    log_message "实验结果摘要(前20行):"
    column -t -s',' "$summary_file" | head -20 | tee -a "$log_file"
fi

for sparsity_ratio in "${sparsity_ratios[@]}"; do
    metrics_file="${results_root}/sparsity_${sparsity_ratio}/ppl_results.csv"
    if [ -f "$metrics_file" ]; then
        log_message ""
        log_message "Sparsity=${sparsity_ratio} 的 PPL 结果(前20行):"
        column -t -s',' "$metrics_file" | head -20 | tee -a "$log_file"
    fi
done

log_message "========================================="
log_message "LLaMA-1 7B 实验脚本执行完毕!"
log_message "========================================="