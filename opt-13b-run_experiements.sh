#!/usr/bin/env bash
set -euo pipefail

# ==================== 配置 ====================
cuda_device=1

model="/groups/public_cluster/home/yh114/workdir/DSnoT/models/opt-13b"
gradient_path="/groups/public_cluster/home/yh114/workdir/Pruner-Zero/gradients/opt/gradients_l2_opt-13b_128_0.pth"

# ==================== Sweep 目标 ====================
# baselines：都不需要 Hyper_m / Lamda

# 你的方法：需要 Hyper_m / Lamda（把这里改成你自己的 prune_method 名称）
my_method="pruner-zero-owl-opt"

# sparsity sweep: 0.1 ~ 0.9
sparsity_ratios=("0.5" "0.6" "0.7")

# 仅 my_method 才用的超参搜索范围
Hyper_m_values=(8 9 10 11 12)
Lamda_values=(0.01 0.03 0.05 0.07
0.09 0.11 0.13 0.15 0.17 0.19)
# 输出设置
results_dir="./opt13b_results/sweep_ppl"
results_csv="${results_dir}/results.csv"
output_dir="${results_dir}/model_output"
mkdir -p "$results_dir" "$output_dir"

# tree json
default_tree="data/best_tree.json"
prunerzero_tree="data/pruner-zero_tree.json"

# 如果你希望“你的方法”也用 pruner-zero_tree.json，就改成 true
my_method_use_prunerzero_tree=false

# ==================== 初始化 results.csv ====================
if [ ! -f "$results_csv" ]; then
  echo "Method,Sparsity,Hyper_m,Lamda,Tree,Actual_Sparsity,PPL,Status,Log" > "$results_csv"
fi

# ==================== 跳过函数 ====================
done_baseline() {
  local method="$1"
  local sparsity="$2"
  # baseline：method+sparsity 唯一键，超参填 NA
  grep -q "^${method},${sparsity},NA,NA,.*SUCCESS" "$results_csv" 2>/dev/null
}

done_my_method() {
  local sparsity="$1"
  local hyper_m="$2"
  local lamda="$3"
  grep -q "^${my_method},${sparsity},${hyper_m},${lamda},.*SUCCESS" "$results_csv" 2>/dev/null
}

# ==================== baseline：只扫 sparsity（无 Hyper_m/Lamda） ====================
echo "========================================="
echo "Baselines: ${baseline_methods[*]}"
echo "Sparsity:  ${sparsity_ratios[*]}"
echo "Results:   $results_csv"
echo "========================================="

for method in "${baseline_methods[@]}"; do
  for sparsity_ratio in "${sparsity_ratios[@]}"; do

    if done_baseline "$method" "$sparsity_ratio"; then
      echo "[skip] baseline 已完成: method=${method}, sparsity=${sparsity_ratio}"
      continue
    fi

    sparsity_tag="${sparsity_ratio/./p}"
    exp_log="${results_dir}/exp_${method}_sp${sparsity_tag}.log"
    start_time=$(date +%s)

    # baseline tree 选择：只有 pruner-zero 用 pruner-zero_tree.json，其它 baseline 用 default_tree（你也可统一）
    json_tree="$default_tree"
    if [[ "$method" == "pruner-zero" ]]; then
      json_tree="$prunerzero_tree"
    fi

    echo ""
    echo "== baseline run: method=${method}, sparsity=${sparsity_ratio}, tree=${json_tree} =="

    # baseline 是否需要 gradient_path？
    # - magnitude/wanda 通常不需要 gradient_path/json_tree
    # - pruner-zero 通常需要 json_tree（你明确要求），gradient_path 是否需要取决于你的实现
    #   我这里保守：baseline pruner-zero 仍然传 gradient_path（如果你确定不需要，可以删掉下面两行）
    extra_args=()
    if [[ "$method" == "pruner-zero" ]]; then
      extra_args+=(--json_tree "$json_tree" --gradient_path "$gradient_path")
    fi

    if CUDA_VISIBLE_DEVICES=$cuda_device \
      python main_opt.py \
        --model "$model" \
        --prune_method "$method" \
        --sparsity_ratio "$sparsity_ratio" \
        --offline \
        --local_datasets_path /groups/public_cluster/home/yh114/workdir/Pruner-Zero/data_hf \
        --sparsity_type unstructured \
        --save "$output_dir" \
        "${extra_args[@]}" \
      2>&1 | tee "$exp_log"; then

      actual_sparsity=$(grep "sparsity sanity check" "$exp_log" | grep -oP '\d+\.\d+' | head -1 || echo "N/A")
      ppl=$(grep "wikitext perplexity" "$exp_log" | grep -oP '\d+(\.\d+)?' | head -1 || echo "N/A")

      echo "${method},${sparsity_ratio},NA,NA,${json_tree},${actual_sparsity},${ppl},SUCCESS,${exp_log}" >> "$results_csv"
      elapsed=$(($(date +%s) - start_time))
      echo "✓ baseline 完成 (耗时: ${elapsed}s, PPL: ${ppl})"
    else
      echo "${method},${sparsity_ratio},NA,NA,${json_tree},N/A,N/A,FAILED,${exp_log}" >> "$results_csv"
      echo "✗ baseline 失败"
    fi

    sleep 1
  done
done

# ==================== 你的方法：扫 sparsity × Hyper_m × Lamda ====================
echo ""
echo "========================================="
echo "My method: ${my_method}"
echo "Sparsity:  ${sparsity_ratios[*]}"
echo "Hyper_m:   ${Hyper_m_values[*]}"
echo "Lamda:     ${Lamda_values[*]}"
echo "========================================="

for sparsity_ratio in "${sparsity_ratios[@]}"; do
  for hyper_m in "${Hyper_m_values[@]}"; do
    for lamda in "${Lamda_values[@]}"; do

      if done_my_method "$sparsity_ratio" "$hyper_m" "$lamda"; then
        echo "[skip] my_method 已完成: sparsity=${sparsity_ratio}, Hyper_m=${hyper_m}, Lamda=${lamda}"
        continue
      fi

      sparsity_tag="${sparsity_ratio/./p}"
      lamda_tag="${lamda/./p}"
      exp_log="${results_dir}/exp_${my_method}_sp${sparsity_tag}_m${hyper_m}_l${lamda_tag}.log"
      start_time=$(date +%s)

      my_tree="$default_tree"
      if $my_method_use_prunerzero_tree; then
        my_tree="$prunerzero_tree"
      fi

      echo ""
      echo "== my_method run: method=${my_method}, sparsity=${sparsity_ratio}, Hyper_m=${hyper_m}, Lamda=${lamda}, tree=${my_tree} =="

      if CUDA_VISIBLE_DEVICES=$cuda_device \
        python main_opt.py \
          --model "$model" \
          --gradient_path "$gradient_path" \
          --json_tree "$my_tree" \
          --prune_method "$my_method" \
          --sparsity_ratio "$sparsity_ratio" \
          --Hyper_m "$hyper_m" \
          --Lamda "$lamda" \
          --offline \
          --local_datasets_path /groups/public_cluster/home/yh114/workdir/Pruner-Zero/data_hf \
          --sparsity_type unstructured \
          --save "$output_dir" \
        2>&1 | tee "$exp_log"; then

        actual_sparsity=$(grep "sparsity sanity check" "$exp_log" | grep -oP '\d+\.\d+' | head -1 || echo "N/A")
        ppl=$(grep "wikitext perplexity" "$exp_log" | grep -oP '\d+(\.\d+)?' | head -1 || echo "N/A")

        echo "${my_method},${sparsity_ratio},${hyper_m},${lamda},${my_tree},${actual_sparsity},${ppl},SUCCESS,${exp_log}" >> "$results_csv"
        elapsed=$(($(date +%s) - start_time))
        echo "✓ my_method 完成 (耗时: ${elapsed}s, PPL: ${ppl})"
      else
        echo "${my_method},${sparsity_ratio},${hyper_m},${lamda},${my_tree},N/A,N/A,FAILED,${exp_log}" >> "$results_csv"
        echo "✗ my_method 失败"
      fi

      sleep 1
    done
  done
done

echo ""
echo "========================================="
echo "全部完成：$results_csv"
echo "========================================="
