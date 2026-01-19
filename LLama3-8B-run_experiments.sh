#!/usr/bin/env bash
set -euo pipefail

# ==================== 配置 ====================
cuda_device=${1:-"0,1,2,3"}
sparsity_ratio=${2:-"0.5"}

model="/groups/public_cluster/home/yh114/workdir/DSnoT/models/Llama-3-8B-Instruct"
gradient_path="/groups/public_cluster/home/yh114/workdir/Pruner-Zero/gradients/llama3/gradients_l2_Llama-3-8B-Instruct_128_0.pth"

# 参数搜索范围
Hyper_m_values=(2 3 4 5 6 7 8)
Lamda_values=(0.01 0.02 0.03 0.04 0.05 0.06 0.07 0.08 0.09 0.10 0.11 0.12 0.13 0.14 0.15 0.16 0.17 0.18 0.19 0.20)

# 输出设置
results_dir="./llama3-8b-experiment_results/${sparsity_ratio}"
results_csv="${results_dir}/results.csv"
output_dir="${results_dir}/model_output"

# ==================== 初始化 ====================
mkdir -p "$results_dir" "$output_dir"

# 创建结果表格（如果不存在）
if [ ! -f "$results_csv" ]; then
    echo "Hyper_m,Lamda,Sparsity,Actual_Sparsity,PPL,BoolQ,RTE,HellaSwag,ARC_c,ARC_e,WinoGrande,OBQA,Avg_Acc,Duration_Sec,Timestamp,Status" > "$results_csv"
fi

echo "========================================="
echo "Llama-3-8B OWL 参数搜索实验"
echo "CUDA设备: $cuda_device"
echo "稀疏率: $sparsity_ratio"
echo "总实验数: $((${#Hyper_m_values[@]} * ${#Lamda_values[@]}))"
echo "结果保存: $results_csv"
echo "========================================="

# ==================== 主循环 ====================
total=$((${#Hyper_m_values[@]} * ${#Lamda_values[@]}))
count=0
success_count=0
failed_count=0
skipped_count=0

for hyper_m in "${Hyper_m_values[@]}"; do
    for lamda in "${Lamda_values[@]}"; do
        count=$((count + 1))

        # 检查是否已完成
        if grep -q "^${hyper_m},${lamda},.*,SUCCESS" "$results_csv" 2>/dev/null; then
            echo "[${count}/${total}] ⊙ 跳过: Hyper_m=${hyper_m}, Lamda=${lamda} (已完成)"
            skipped_count=$((skipped_count + 1))
            continue
        fi

        echo ""
        echo "========================================"
        echo "[${count}/${total}] ► 运行实验"
        echo "参数: Hyper_m=${hyper_m}, Lamda=${lamda}"
        echo "========================================"

        exp_log="${results_dir}/exp_m${hyper_m}_l${lamda}.log"
        start_time=$(date +%s)
        timestamp=$(date '+%Y-%m-%d %H:%M:%S')

        # 运行实验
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

            elapsed=$(($(date +%s) - start_time))

            # 提取结果
            actual_sparsity=$(grep "sparsity sanity check" "$exp_log" | grep -oP '\d+\.\d+' | head -1 || echo "N/A")
            ppl=$(grep "wikitext perplexity" "$exp_log" | grep -oP '\d+\.\d+' | head -1 || echo "N/A")

            # 提取零样本任务准确率
            boolq=$(grep -oP 'boolq[:\s]+\K[\d.]+' "$exp_log" | tail -1 || echo "N/A")
            rte=$(grep -oP 'rte[:\s]+\K[\d.]+' "$exp_log" | tail -1 || echo "N/A")
            hellaswag=$(grep -oP 'hellaswag[:\s]+\K[\d.]+' "$exp_log" | tail -1 || echo "N/A")
            arc_c=$(grep -oP 'arc_challenge[:\s]+\K[\d.]+' "$exp_log" | tail -1 || echo "N/A")
            arc_e=$(grep -oP 'arc_easy[:\s]+\K[\d.]+' "$exp_log" | tail -1 || echo "N/A")
            wino=$(grep -oP 'winogrande[:\s]+\K[\d.]+' "$exp_log" | tail -1 || echo "N/A")
            obqa=$(grep -oP 'openbookqa[:\s]+\K[\d.]+' "$exp_log" | tail -1 || echo "N/A")

            # 计算平均准确率
            avg=$(python3 -c "
import sys
vals = ['$boolq', '$rte', '$hellaswag', '$arc_c', '$arc_e', '$wino', '$obqa']
scores = [float(v) for v in vals if v != 'N/A']
print(f'{sum(scores)/len(scores):.4f}' if scores else 'N/A')
" 2>/dev/null || echo "N/A")

            # 保存结果
            echo "${hyper_m},${lamda},${sparsity_ratio},${actual_sparsity},${ppl},${boolq},${rte},${hellaswag},${arc_c},${arc_e},${wino},${obqa},${avg},${elapsed},${timestamp},SUCCESS" >> "$results_csv"

            success_count=$((success_count + 1))
            echo "✓ 完成 (耗时: ${elapsed}s)"
            echo "  PPL: ${ppl}"
            echo "  实际稀疏度: ${actual_sparsity}"
            echo "  平均准确率: ${avg}"
        else
            elapsed=$(($(date +%s) - start_time))
            echo "${hyper_m},${lamda},${sparsity_ratio},N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,N/A,${elapsed},${timestamp},FAILED" >> "$results_csv"
            failed_count=$((failed_count + 1))
            echo "✗ 失败 (耗时: ${elapsed}s)"
        fi

        # 打印进度摘要
        echo ""
        echo "进度: ${count}/${total} (成功: ${success_count}, 失败: ${failed_count}, 跳过: ${skipped_count})"

        # GPU内存清理
        sleep 3
    done
done

# ==================== 结果总结 ====================
echo ""
echo "========================================="
echo "所有实验完成!"
echo "========================================="
echo "总数: ${total}"
echo "  成功: ${success_count}"
echo "  失败: ${failed_count}"
echo "  跳过: ${skipped_count}"
echo "========================================="
echo ""
echo "完整结果表格:"
echo ""
column -t -s',' "$results_csv" | head -20

# 保存格式化的表格
column -t -s',' "$results_csv" > "${results_dir}/results_formatted.txt"
echo ""
echo "格式化表格已保存: ${results_dir}/results_formatted.txt"

# ==================== 最佳结果分析 ====================
echo ""
echo "========================================="
echo "最佳结果分析"
echo "========================================="

python3 << 'EOF'
import csv
import sys

results_file = sys.argv[1] if len(sys.argv) > 1 else './llama3_8b_results/0.5/results.csv'

try:
    with open(results_file, 'r') as f:
        rows = [r for r in csv.DictReader(f) if r['Status'] == 'SUCCESS']

    if not rows:
        print('⚠ 没有成功完成的实验')
        sys.exit(0)

    print(f'成功完成实验数: {len(rows)}\n')

    # 1. 最低PPL
    valid_ppl = [(r, float(r['PPL'])) for r in rows if r['PPL'] != 'N/A']
    if valid_ppl:
        best_ppl = min(valid_ppl, key=lambda x: x[1])
        print('【最低困惑度 (PPL)】')
        print(f'  PPL: {best_ppl[1]:.4f}')
        print(f'  参数: Hyper_m={best_ppl[0]["Hyper_m"]}, Lamda={best_ppl[0]["Lamda"]}')
        print(f'  实际稀疏度: {best_ppl[0]["Actual_Sparsity"]}')
        print(f'  平均准确率: {best_ppl[0]["Avg_Acc"]}')
        print()

    # 2. 最高平均准确率
    valid_acc = [(r, float(r['Avg_Acc'])) for r in rows if r['Avg_Acc'] != 'N/A']
    if valid_acc:
        best_acc = max(valid_acc, key=lambda x: x[1])
        print('【最高平均准确率】')
        print(f'  平均准确率: {best_acc[1]:.4f}')
        print(f'  参数: Hyper_m={best_acc[0]["Hyper_m"]}, Lamda={best_acc[0]["Lamda"]}')
        print(f'  PPL: {best_acc[0]["PPL"]}')
        print(f'  实际稀疏度: {best_acc[0]["Actual_Sparsity"]}')
        print()

    # 3. 综合最佳（PPL和准确率的平衡）
    # 归一化 PPL 和准确率，然后计算综合得分
    if valid_ppl and valid_acc:
        ppls = [x[1] for x in valid_ppl]
        accs = [x[1] for x in valid_acc]

        min_ppl, max_ppl = min(ppls), max(ppls)
        min_acc, max_acc = min(accs), max(accs)

        scores = []
        for r in rows:
            if r['PPL'] != 'N/A' and r['Avg_Acc'] != 'N/A':
                ppl = float(r['PPL'])
                acc = float(r['Avg_Acc'])

                # 归一化 (PPL越小越好，ACC越大越好)
                norm_ppl = (max_ppl - ppl) / (max_ppl - min_ppl) if max_ppl > min_ppl else 1.0
                norm_acc = (acc - min_acc) / (max_acc - min_acc) if max_acc > min_acc else 1.0

                # 综合得分 (权重可调整)
                combined_score = 0.4 * norm_ppl + 0.6 * norm_acc
                scores.append((r, combined_score))

        if scores:
            best_combined = max(scores, key=lambda x: x[1])
            print('【综合最佳 (平衡PPL和准确率)】')
            print(f'  综合得分: {best_combined[1]:.4f}')
            print(f'  参数: Hyper_m={best_combined[0]["Hyper_m"]}, Lamda={best_combined[0]["Lamda"]}')
            print(f'  PPL: {best_combined[0]["PPL"]}')
            print(f'  平均准确率: {best_combined[0]["Avg_Acc"]}')
            print(f'  实际稀疏度: {best_combined[0]["Actual_Sparsity"]}')
            print()

    # 4. Top-5 配置
    print('【Top-5 配置 (按PPL排序)】')
    top5_ppl = sorted(valid_ppl, key=lambda x: x[1])[:5]
    for i, (r, ppl) in enumerate(top5_ppl, 1):
        print(f'{i}. Hyper_m={r["Hyper_m"]}, Lamda={r["Lamda"]}: '
              f'PPL={ppl:.4f}, Acc={r["Avg_Acc"]}, Sparsity={r["Actual_Sparsity"]}')

except Exception as e:
    print(f'错误: {e}')
    import traceback
    traceback.print_exc()

EOF "${results_csv}"

echo "========================================="

# 生成简单的统计报告
stats_file="${results_dir}/statistics.txt"
{
    echo "========================================="
    echo "Llama-3-8B OWL 参数搜索统计报告"
    echo "========================================="
    echo "生成时间: $(date)"
    echo ""
    echo "实验配置:"
    echo "  模型: Llama-3-8B"
    echo "  稀疏率: ${sparsity_ratio}"
    echo "  Hyper_m 范围: ${Hyper_m_values[*]}"
    echo "  Lamda 范围: ${Lamda_values[*]}"
    echo ""
    echo "实验统计:"
    echo "  总数: ${total}"
    echo "  成功: ${success_count}"
    echo "  失败: ${failed_count}"
    echo "  跳过: ${skipped_count}"
    echo ""
    echo "========================================="
} > "$stats_file"

echo ""
echo "统计报告已保存: $stats_file"
echo ""
echo "所有结果文件:"
echo "  - CSV结果: $results_csv"
echo "  - 格式化表格: ${results_dir}/results_formatted.txt"
echo "  - 统计报告: $stats_file"
echo "  - 实验日志: ${results_dir}/exp_m*_l*.log"
echo ""
echo "========================================="
echo "查看最佳结果: cat $stats_file"
echo "查看完整结果: cat $results_csv"
echo "========================================="