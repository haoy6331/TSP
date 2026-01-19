#!/usr/bin/env bash
set -euo pipefail

# ==================== 配置区域 ====================
# CUDA设备
cuda_device=0,1,2,3

# 稀疏度比例
sparsity_ratio=0.5

# 模型路径
model="/groups/public_cluster/home/yh114/workdir/DSnoT/models/decapoda-research-llama-65B-hf"
gradient_path="/groups/public_cluster/home/yh114/workdir/Pruner-Zero/gradients/llama1/gradients_l2_decapoda-research-llama-65B-hf_128_0.pth"

# 定义要尝试的参数值
Hyper_m_values=(3 4 5 6)
Lamda_values=(0.01 0.02 0.03 0.04 0.05 0.06 0.07 0.08 0.09 0.10 0.11 0.12 0.13 0.14 0.15 0.16 0.17 0.18 0.19 0.20)

# 结果保存目录
results_dir="./65b-experiment_results/0.5"
log_file="${results_dir}/65b-experiment_log.txt"
summary_file="${results_dir}/65b-results_summary.csv"
metrics_file="${results_dir}/65b-metrics_summary.csv"  # 新增：指标汇总文件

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

# 初始化指标CSV文件 - 新增
if [ ! -f "$metrics_file" ]; then
    echo "Hyper_m,Lamda,Sparsity_Ratio,Actual_Sparsity,PPL,BoolQ,RTE,HellaSwag,ARC_Challenge,ARC_Easy,WinoGrande,OpenBookQA,Avg_ZeroShot,Status" > "$metrics_file"
fi

# ==================== 日志函数 ====================
log_message() {
    local message="$1"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $message" | tee -a "$log_file"
}

# ==================== 从日志文件提取指标 ====================
extract_metrics() {
    local exp_log="$1"
    local output_dir="$2"

    # 初始化所有指标为N/A
    local ppl="N/A"
    local actual_sparsity="N/A"
    local boolq="N/A"
    local rte="N/A"
    local hellaswag="N/A"
    local arc_challenge="N/A"
    local arc_easy="N/A"
    local winogrande="N/A"
    local openbookqa="N/A"
    local avg_zeroshot="N/A"

    # 从日志文件中提取PPL
    if [ -f "$exp_log" ]; then
        ppl=$(grep "wikitext perplexity" "$exp_log" | tail -1 | grep -oP '\d+\.\d+' || echo "N/A")
        actual_sparsity=$(grep "sparsity sanity check" "$exp_log" | tail -1 | grep -oP '\d+\.\d+' || echo "N/A")
    fi

    # 尝试从JSON结果文件中提取Zero-shot指标
    local json_file="${output_dir}/log_lm_eval_TSP.json"
    if [ -f "$json_file" ]; then
        # 使用python解析JSON（如果有jq命令会更简单）
        local metrics=$(python3 -c "
import json
import sys

try:
    with open('${json_file}', 'r') as f:
        data = json.load(f)

    if data.get('status') == 'success' and 'scores' in data:
        scores = data['scores']
        print(f\"{scores.get('boolq', 'N/A')},{scores.get('rte', 'N/A')},{scores.get('hellaswag', 'N/A')},{scores.get('arc_challenge', 'N/A')},{scores.get('arc_easy', 'N/A')},{scores.get('winogrande', 'N/A')},{scores.get('openbookqa', 'N/A')}\")

        # 计算平均值（排除N/A）
        valid_scores = [v for v in scores.values() if isinstance(v, (int, float))]
        if valid_scores:
            avg = sum(valid_scores) / len(valid_scores)
            print(f\"{avg:.2f}\", file=sys.stderr)
        else:
            print('N/A', file=sys.stderr)
    else:
        print('N/A,N/A,N/A,N/A,N/A,N/A,N/A')
        print('N/A', file=sys.stderr)
except Exception as e:
    print('N/A,N/A,N/A,N/A,N/A,N/A,N/A')
    print('N/A', file=sys.stderr)
" 2>&1)

        # 分离输出和stderr
        boolq=$(echo "$metrics" | head -1 | cut -d',' -f1)
        rte=$(echo "$metrics" | head -1 | cut -d',' -f2)
        hellaswag=$(echo "$metrics" | head -1 | cut -d',' -f3)
        arc_challenge=$(echo "$metrics" | head -1 | cut -d',' -f4)
        arc_easy=$(echo "$metrics" | head -1 | cut -d',' -f5)
        winogrande=$(echo "$metrics" | head -1 | cut -d',' -f6)
        openbookqa=$(echo "$metrics" | head -1 | cut -d',' -f7)
        avg_zeroshot=$(echo "$metrics" | tail -1)
    else
        # 如果JSON不存在，尝试从普通日志文件中提取
        if [ -f "${output_dir}/log_TSP.txt" ]; then
            local log_txt="${output_dir}/log_TSP.txt"

            # 提取zero_shot结果行
            if grep -q "zero_shot_results" "$log_txt"; then
                local zs_line=$(grep "zero_shot_results" "$log_txt" | tail -1)

                # 解析每个任务的分数
                boolq=$(echo "$zs_line" | grep -oP 'boolq:\K[\d.]+' || echo "N/A")
                rte=$(echo "$zs_line" | grep -oP 'rte:\K[\d.]+' || echo "N/A")
                hellaswag=$(echo "$zs_line" | grep -oP 'hellaswag:\K[\d.]+' || echo "N/A")
                arc_challenge=$(echo "$zs_line" | grep -oP 'arc_challenge:\K[\d.]+' || echo "N/A")
                arc_easy=$(echo "$zs_line" | grep -oP 'arc_easy:\K[\d.]+' || echo "N/A")
                winogrande=$(echo "$zs_line" | grep -oP 'winogrande:\K[\d.]+' || echo "N/A")
                openbookqa=$(echo "$zs_line" | grep -oP 'openbookqa:\K[\d.]+' || echo "N/A")

                # 计算平均值
                avg_zeroshot=$(python3 -c "
scores = [${boolq}, ${rte}, ${hellaswag}, ${arc_challenge}, ${arc_easy}, ${winogrande}, ${openbookqa}]
valid = [s for s in scores if str(s) != 'N/A']
print(f'{sum(valid)/len(valid):.2f}' if valid else 'N/A')
" 2>/dev/null || echo "N/A")
            fi
        fi
    fi

    # 返回所有指标（通过echo）
    echo "${actual_sparsity},${ppl},${boolq},${rte},${hellaswag},${arc_challenge},${arc_easy},${winogrande},${openbookqa},${avg_zeroshot}"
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
log_message "结果将保存到: ${metrics_file}"
log_message "========================================="

experiment_count=0
skipped_count=0
total_experiments=$((${#Hyper_m_values[@]} * ${#Lamda_values[@]}))

for hyper_m in "${Hyper_m_values[@]}"; do
    for lamda in "${Lamda_values[@]}"; do
        experiment_count=$((experiment_count + 1))

        # 创建实验特定的输出目录
        exp_name="m${hyper_m}_l${lamda}"
        output_dir="out/llama1_65b/unstructured/TSP/${exp_name}"
        exp_log="${results_dir}/exp_${exp_name}.log"

        # 检查实验是否已完成
        if is_experiment_completed "$hyper_m" "$lamda" "$output_dir"; then
            skipped_count=$((skipped_count + 1))
            log_message "----------------------------------------"
            log_message "实验 ${experiment_count}/${total_experiments} [SKIPPED]"
            log_message "参数: Hyper_m=${hyper_m}, Lamda=${lamda}"
            log_message "原因: 实验已完成,跳过执行"
            log_message "输出目录: ${output_dir}"

            # 即使跳过实验，也尝试提取已有的指标（如果CSV中没有记录的话）
            if ! grep -q "^${hyper_m},${lamda}," "$metrics_file" 2>/dev/null; then
                log_message "提取已完成实验的指标..."
                metrics=$(extract_metrics "$exp_log" "$output_dir")
                echo "${hyper_m},${lamda},${sparsity_ratio},${metrics},SKIPPED" >> "$metrics_file"
            fi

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

        # 提取并保存指标到metrics CSV - 新增
        log_message "提取实验指标..."
        metrics=$(extract_metrics "$exp_log" "$output_dir")
        echo "${hyper_m},${lamda},${sparsity_ratio},${metrics},${status}" >> "$metrics_file"
        log_message "指标已保存到: ${metrics_file}"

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
log_message "指标摘要保存在: ${metrics_file}"
log_message "详细日志保存在: ${log_file}"
log_message "========================================="

# 显示结果摘要
if [ -f "$summary_file" ]; then
    log_message ""
    log_message "实验结果摘要:"
    column -t -s',' "$summary_file" | head -20 | tee -a "$log_file"
fi

# 显示指标摘要 - 新增
if [ -f "$metrics_file" ]; then
    log_message ""
    log_message "指标结果摘要:"
    column -t -s',' "$metrics_file" | head -20 | tee -a "$log_file"

    # 生成最佳结果分析
    log_message ""
    log_message "========================================="
    log_message "最佳结果分析:"
    log_message "========================================="

    # 找出PPL最低的配置
    if command -v python3 &> /dev/null; then
        python3 -c "
import csv
import sys

try:
    with open('${metrics_file}', 'r') as f:
        reader = csv.DictReader(f)
        rows = [r for r in reader if r['Status'] == 'SUCCESS']

    if not rows:
        print('没有成功完成的实验')
        sys.exit(0)

    # 找出最低PPL
    valid_ppl = [(r, float(r['PPL'])) for r in rows if r['PPL'] != 'N/A']
    if valid_ppl:
        best_ppl = min(valid_ppl, key=lambda x: x[1])
        print(f'最低PPL: {best_ppl[1]:.4f}')
        print(f'  参数: Hyper_m={best_ppl[0][\"Hyper_m\"]}, Lamda={best_ppl[0][\"Lamda\"]}')
        print(f'  Zero-shot平均: {best_ppl[0][\"Avg_ZeroShot\"]}')

    # 找出Zero-shot最高的配置
    valid_zs = [(r, float(r['Avg_ZeroShot'])) for r in rows if r['Avg_ZeroShot'] != 'N/A']
    if valid_zs:
        best_zs = max(valid_zs, key=lambda x: x[1])
        print(f'\\n最高Zero-shot平均: {best_zs[1]:.2f}%')
        print(f'  参数: Hyper_m={best_zs[0][\"Hyper_m\"]}, Lamda={best_zs[0][\"Lamda\"]}')
        print(f'  PPL: {best_zs[0][\"PPL\"]}')

except Exception as e:
    print(f'分析出错: {e}')
" | tee -a "$log_file"
    fi
fi

log_message "========================================="
log_message "实验脚本执行完毕!"
log_message "========================================="