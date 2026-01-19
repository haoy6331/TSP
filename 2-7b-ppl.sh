#!/usr/bin/env bash
set -euo pipefail

# ==================== 配置区域 ====================
# CUDA设备
cuda_device=2

# 稀疏度列表（10% ~ 90%）
sparsity_ratios=(0.5 0.6 0.7)

# 模型路径（按你要求）
model="/groups/public_cluster/home/yh114/workdir/DSnoT/models/Llama-2-7b-hf"

# 梯度路径（按你要求）
gradient_path="/groups/public_cluster/home/yh114/workdir/Pruner-Zero/gradients/llama2/gradients_aggregrate_norm_l2_model_Llama-2-7b-hf_128_0.pth"

# 需要搜索的参数
Hyper_m_values=(3)
Lamda_values=(0)

# 总结果根目录（按模型改一下名字）
results_root="./llama2-7b-experiment_results"
log_file="${results_root}/experiment_log.txt"
summary_file="${results_root}/results_summary.csv"   # 汇总所有稀疏度的实验状态

# ==================== 跳过控制 ====================
# 设置为 true 跳过已完成的实验,false 重新运行所有实验
SKIP_COMPLETED=true

# 检查实验完成的方式:
# "output_dir" - 检查输出目录是否存在且非空
# "log_file" - 检查实验日志文件是否存在
# "csv_success" - 检查CSV中是否有成功记录
# "all" - 同时检查输出目录和CSV记录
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

    # 输出: 实际稀疏度, PPL
    echo "${actual_sparsity},${ppl}"
}

# ==================== 检查实验是否已完成 ====================
is_experiment_completed() {
    local hyper_m=$1
    local lamda=$2
    local output_dir=$3

    if [ "$SKIP_COMPLETED" = false ]; then
        return 1  # 不跳过
    fi

    local completed=false

    case "$CHECK_METHOD" in
        "output_dir")
            if [ -d "$output_dir" ] && [ -n "$(ls -A "$output_dir" 2>/dev/null)" ]; then
                completed=true
            fi
            ;;
        "log_file")
            # 这里仅判断 out 目录，详细日志在外层控制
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
log_message "开始参数搜索实验（只测试 PPL）"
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
    # 每个稀疏度一个子目录，里面放这一档稀疏度的日志 + PPL 表
    results_dir="${results_root}/sparsity_${sparsity_ratio}"
    mkdir -p "$results_dir"

    # 该稀疏度下的 PPL 结果表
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

            # main.py 的保存目录（仍然为每个参数一个输出，防止覆盖）
            exp_name="m${hyper_m}_l${lamda}"
            output_dir="out/llama2_7b/unstructured/TSP/s${sparsity_ratio}/${exp_name}"
            mkdir -p "$output_dir"

            # 日志（在当前稀疏度子目录里，一档 sparsity 一个目录，里面多个 log）
            exp_log="${results_dir}/exp_${exp_name}.log"

            # 检查是否已完成
            if is_experiment_completed "$hyper_m" "$lamda" "$output_dir"; then
                skipped_count=$((skipped_count + 1))
                log_message "----------------------------------------"
                log_message "实验 ${experiment_count}/${total_experiments} [SKIPPED]"
                log_message "参数: Sparsity=${sparsity_ratio}, Hyper_m=${hyper_m}, Lamda=${lamda}"
                log_message "输出目录: ${output_dir}"

                # 如果该稀疏度的 PPL 表里还没有这条记录，尝试从旧日志补一条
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

            # 记录开始时间
            start_time=$(date '+%Y-%m-%d %H:%M:%S')
            start_timestamp=$(date +%s)

            # 运行实验：只做 PPL，不做 zero-shot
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

            # 记录结束时间
            end_time=$(date '+%Y-%m-%d %H:%M:%S')
            end_timestamp=$(date +%s)
            duration=$((end_timestamp - start_timestamp))
            duration_formatted=$(printf '%02d:%02d:%02d' $((duration/3600)) $((duration%3600/60)) $((duration%60)))

            # 写入总 summary（方便全局查看）
            echo "${hyper_m},${lamda},${sparsity_ratio},${output_dir},${status},${start_time},${end_time},${duration_formatted}," >> "$summary_file"

            # 从日志里提取 PPL，并写入当前稀疏度的 PPL 表
            log_message "提取 PPL 并写入: ${metrics_file}"
            metrics=$(extract_metrics "$exp_log")
            echo "${hyper_m},${lamda},${sparsity_ratio},${metrics},${status}" >> "$metrics_file"
            log_message "耗时: ${duration_formatted}"

            # 小睡一下，避免太猛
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

# 显示 summary 前几行
if [ -f "$summary_file" ]; then
    log_message ""
    log_message "实验结果摘要(前20行):"
    column -t -s',' "$summary_file" | head -20 | tee -a "$log_file"
fi

# 显示每个稀疏度的 PPL 表头几行
for sparsity_ratio in "${sparsity_ratios[@]}"; do
    metrics_file="${results_root}/sparsity_${sparsity_ratio}/ppl_results.csv"
    if [ -f "$metrics_file" ]; then
        log_message ""
        log_message "Sparsity=${sparsity_ratio} 的 PPL 结果(前20行):"
        column -t -s',' "$metrics_file" | head -20 | tee -a "$log_file"
    fi
done

log_message "========================================="
log_message "脚本执行完毕!"
log_message "========================================="
