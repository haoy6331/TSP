#!/usr/bin/env bash
set -euo pipefail

# ==================== 配置区域 ====================
# CUDA设备
cuda_device=0,1

# 稀疏度列表
sparsity_ratios=(0.5 0.6 0.7)

# 模型路径
model="/groups/public_cluster/home/yh114/workdir/DSnoT/models/decapoda-research-llama-30B-hf"

# 梯度路径（仅用于 pruner-zero）
gradient_path="/groups/public_cluster/home/yh114/workdir/Pruner-Zero/gradients/llama1/gradients_l2_decapoda-research-llama-30B-hf_128_0.pth"

# 剪枝方法列表
prune_methods=("pruner-zero" "ria")

# 总结果根目录
results_root="./30b-experiment_results/baseline"
log_file="${results_root}/experiment_log.txt"
summary_file="${results_root}/results_summary.csv"
metrics_file="${results_root}/metrics_summary.csv"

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

# 初始化指标汇总 CSV（包含零样本结果）
if [ ! -f "$metrics_file" ]; then
    echo "Prune_Method,Sparsity_Ratio,Actual_Sparsity,PPL,BoolQ,RTE,HellaSwag,ARC_Challenge,ARC_Easy,WinoGrande,OpenBookQA,Avg_ZeroShot,Status" > "$metrics_file"
fi

# ==================== 日志函数 ====================
log_message() {
    local message="$1"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] $message" | tee -a "$log_file"
}

# ==================== 从日志文件提取指标（PPL + Zero-shot） ====================
extract_metrics() {
    local exp_log="$1"
    local output_dir="$2"
    local method="$3"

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

    # 从日志文件中提取PPL和实际稀疏度
    if [ -f "$exp_log" ]; then
        ppl=$(grep "wikitext perplexity" "$exp_log" | tail -1 | grep -oP '\d+\.\d+' || echo "N/A")
        actual_sparsity=$(grep "sparsity sanity check" "$exp_log" | tail -1 | grep -oP '\d+\.\d+' || echo "N/A")
    fi

    # 尝试从JSON结果文件中提取Zero-shot指标
    local json_file="${output_dir}/log_lm_eval_${method}.json"
    if [ -f "$json_file" ]; then
        local metrics=$(python3 -c "
import json
import sys

try:
    with open('${json_file}', 'r') as f:
        data = json.load(f)

    if data.get('status') == 'success' and 'scores' in data:
        scores = data['scores']
        print(f\"{scores.get('boolq', 'N/A')},{scores.get('rte', 'N/A')},{scores.get('hellaswag', 'N/A')},{scores.get('arc_challenge', 'N/A')},{scores.get('arc_easy', 'N/A')},{scores.get('winogrande', 'N/A')},{scores.get('openbookqa', 'N/A')}\")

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
        local log_txt="${output_dir}/log_${method}.txt"
        if [ -f "$log_txt" ] && grep -q "zero_shot_results" "$log_txt"; then
            local zs_line=$(grep "zero_shot_results" "$log_txt" | tail -1)

            boolq=$(echo "$zs_line" | grep -oP 'boolq:\K[\d.]+' || echo "N/A")
            rte=$(echo "$zs_line" | grep -oP 'rte:\K[\d.]+' || echo "N/A")
            hellaswag=$(echo "$zs_line" | grep -oP 'hellaswag:\K[\d.]+' || echo "N/A")
            arc_challenge=$(echo "$zs_line" | grep -oP 'arc_challenge:\K[\d.]+' || echo "N/A")
            arc_easy=$(echo "$zs_line" | grep -oP 'arc_easy:\K[\d.]+' || echo "N/A")
            winogrande=$(echo "$zs_line" | grep -oP 'winogrande:\K[\d.]+' || echo "N/A")
            openbookqa=$(echo "$zs_line" | grep -oP 'openbookqa:\K[\d.]+' || echo "N/A")

            avg_zeroshot=$(python3 -c "
scores = ['${boolq}', '${rte}', '${hellaswag}', '${arc_challenge}', '${arc_easy}', '${winogrande}', '${openbookqa}']
valid = [float(s) for s in scores if s != 'N/A']
print(f'{sum(valid)/len(valid):.2f}' if valid else 'N/A')
" 2>/dev/null || echo "N/A")
        fi
    fi

    echo "${actual_sparsity},${ppl},${boolq},${rte},${hellaswag},${arc_challenge},${arc_easy},${winogrande},${openbookqa},${avg_zeroshot}"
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
        --eval_zero_shot \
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
log_message "开始 LLaMA-30B 多方法剪枝实验（PPL + Zero-shot）"
log_message "模型: ${model}"
log_message "梯度 (pruner-zero): ${gradient_path}"
log_message "剪枝方法: ${prune_methods[*]}"
log_message "Sparsity 候选值: ${sparsity_ratios[*]}"
log_message "跳过已完成实验: ${SKIP_COMPLETED}"
log_message "检查方式: ${CHECK_METHOD}"
log_message "总实验数: ${total_experiments}"
log_message "指标结果保存到: ${metrics_file}"
log_message "========================================="

experiment_count=0
skipped_count=0

for method in "${prune_methods[@]}"; do
    log_message ""
    log_message "======== 当前剪枝方法: ${method} ========"

    method_results_dir="${results_root}/${method}"
    mkdir -p "$method_results_dir"

    # 每个方法一个汇总的 metrics 文件
    method_metrics_file="${method_results_dir}/metrics_results.csv"
    if [ ! -f "$method_metrics_file" ]; then
        echo "Prune_Method,Sparsity_Ratio,Actual_Sparsity,PPL,BoolQ,RTE,HellaSwag,ARC_Challenge,ARC_Easy,WinoGrande,OpenBookQA,Avg_ZeroShot,Status" > "$method_metrics_file"
    fi

    for sparsity_ratio in "${sparsity_ratios[@]}"; do
        experiment_count=$((experiment_count + 1))

        output_dir="out/llama1_30b/unstructured/${method}/s${sparsity_ratio}"
        mkdir -p "$output_dir"
        exp_log="${method_results_dir}/exp_s${sparsity_ratio}.log"

        # 检查是否已完成
        if is_experiment_completed "$method" "$sparsity_ratio" "$output_dir"; then
            skipped_count=$((skipped_count + 1))
            log_message "----------------------------------------"
            log_message "实验 ${experiment_count}/${total_experiments} [SKIPPED]"
            log_message "参数: Method=${method}, Sparsity=${sparsity_ratio}"

            # 即使跳过也尝试提取已有指标
            if ! grep -q "^${method},${sparsity_ratio}," "$method_metrics_file" 2>/dev/null; then
                log_message "提取已完成实验的指标..."
                metrics=$(extract_metrics "$exp_log" "$output_dir" "$method")
                echo "${method},${sparsity_ratio},${metrics},SKIPPED" >> "$method_metrics_file"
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

        # 提取并保存指标
        log_message "提取实验指标..."
        metrics=$(extract_metrics "$exp_log" "$output_dir" "$method")
        echo "${method},${sparsity_ratio},${metrics},${status}" >> "$method_metrics_file"
        echo "${method},${sparsity_ratio},${metrics},${status}" >> "$metrics_file"
        log_message "指标已保存"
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
log_message "Metrics file: ${metrics_file}"
log_message "========================================="

# 显示结果摘要
if [ -f "$summary_file" ]; then
    log_message ""
    log_message "实验结果摘要:"
    column -t -s',' "$summary_file" | tee -a "$log_file"
fi

# 显示指标摘要
if [ -f "$metrics_file" ]; then
    log_message ""
    log_message "指标结果摘要:"
    column -t -s',' "$metrics_file" | tee -a "$log_file"

    # 生成最佳结果分析
    log_message ""
    log_message "========================================="
    log_message "最佳结果分析:"
    log_message "========================================="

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

    # 按方法分组分析
    methods = set(r['Prune_Method'] for r in rows)

    for method in sorted(methods):
        method_rows = [r for r in rows if r['Prune_Method'] == method]
        print(f'\\n===== {method} =====')

        # 找出最低PPL
        valid_ppl = [(r, float(r['PPL'])) for r in method_rows if r['PPL'] != 'N/A']
        if valid_ppl:
            best_ppl = min(valid_ppl, key=lambda x: x[1])
            print(f'  最低PPL: {best_ppl[1]:.4f} (Sparsity={best_ppl[0][\"Sparsity_Ratio\"]})')

        # 找出最高Zero-shot
        valid_zs = [(r, float(r['Avg_ZeroShot'])) for r in method_rows if r['Avg_ZeroShot'] != 'N/A']
        if valid_zs:
            best_zs = max(valid_zs, key=lambda x: x[1])
            print(f'  最高Zero-shot: {best_zs[1]:.2f}% (Sparsity={best_zs[0][\"Sparsity_Ratio\"]})')

    # 全局最佳
    print('\\n===== 全局最佳 =====')
    all_valid_ppl = [(r, float(r['PPL'])) for r in rows if r['PPL'] != 'N/A']
    if all_valid_ppl:
        best = min(all_valid_ppl, key=lambda x: x[1])
        print(f'最低PPL: {best[1]:.4f}')
        print(f'  方法: {best[0][\"Prune_Method\"]}, Sparsity: {best[0][\"Sparsity_Ratio\"]}')
        print(f'  Zero-shot平均: {best[0][\"Avg_ZeroShot\"]}')

    all_valid_zs = [(r, float(r['Avg_ZeroShot'])) for r in rows if r['Avg_ZeroShot'] != 'N/A']
    if all_valid_zs:
        best = max(all_valid_zs, key=lambda x: x[1])
        print(f'\\n最高Zero-shot: {best[1]:.2f}%')
        print(f'  方法: {best[0][\"Prune_Method\"]}, Sparsity: {best[0][\"Sparsity_Ratio\"]}')
        print(f'  PPL: {best[0][\"PPL\"]}')

except Exception as e:
    print(f'分析出错: {e}')
" | tee -a "$log_file"
fi

# 显示每个方法的详细结果
for method in "${prune_methods[@]}"; do
    method_metrics_file="${results_root}/${method}/metrics_results.csv"
    if [ -f "$method_metrics_file" ]; then
        log_message ""
        log_message "Method=${method} 的详细结果:"
        column -t -s',' "$method_metrics_file" | tee -a "$log_file"
    fi
done

log_message "========================================="
log_message "LLaMA-30B 多方法剪枝实验脚本执行完毕!"
log_message "========================================="