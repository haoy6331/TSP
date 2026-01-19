import warnings

warnings.filterwarnings("ignore", category=FutureWarning, module="transformers")
import argparse
import os
import time
import numpy as np
import json
import torch
import tempfile
import shutil
from transformers import AutoTokenizer, AutoModelForCausalLM
from importlib.metadata import version

from lib.prune import (prune_wanda, prune_magnitude, prune_sparsegpt, prune_ablate,
                       check_sparsity, find_layers, prune_TSP, prune_pruner_zero,
                       prune_ria, prune_ria_owl)  # 添加RIA导入
from lib.eval import eval_ppl, eval_zero_shot, eval_gsm8k  # 添加eval_gsm8k导入

from lib.gptree import GPTree

print('torch', version('torch'))
print('transformers', version('transformers'))
print('accelerate', version('accelerate'))
print('# of gpus: ', torch.cuda.device_count())


def get_llm(model_name, cache_dir="llm_weights"):
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        cache_dir=cache_dir,
        low_cpu_mem_usage=True,
        device_map="auto"
    )

    model.seqlen = min(model.config.max_position_embeddings, 8192)
    return model


def main():
    # ============= 设置临时目录到空间充足的位置 =============
    TEMP_DIR = "/groups/public_cluster/home/yh114/tmp"
    os.makedirs(TEMP_DIR, exist_ok=True)
    tempfile.tempdir = TEMP_DIR
    os.environ['TMPDIR'] = TEMP_DIR
    print(f"临时目录已设置为: {TEMP_DIR}")
    # ====================================================
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, help='LLaMA model')
    parser.add_argument('--seed', type=int, default=0, help='Seed for sampling the calibration data.')
    parser.add_argument('--nsamples', type=int, default=128, help='Number of calibration samples.')
    parser.add_argument('--sparsity_ratio', type=float, default=0, help='Sparsity level')
    parser.add_argument("--sparsity_type", type=str, default="unstructured", choices=["unstructured", "4:8", "2:4"])
    parser.add_argument("--prune_method", type=str, choices=[
        "magnitude", "wanda", "sparsegpt",
        "ablate_mag_seq", "ablate_wanda_seq", "ablate_mag_iter",
        "ablate_wanda_iter", "search", "pruner-zero",
        "ablate_prunerzero_seq", "ablate_prunerzero_iter",
        "TSP",
        # ========== 新增RIA方法 ==========
        "ria",  # 基础RIA剪枝
        "ria-owl"  # RIA + OWL层级稀疏度分配
    ])
    parser.add_argument("--cache_dir", default="llm_weights", type=str)
    parser.add_argument('--use_variant', action="store_true",
                        help="whether to use the wanda variant described in the appendix")
    parser.add_argument('--save', type=str, default=None, help='Path to save results.')
    parser.add_argument('--save_model', type=str, default=None, help='Path to save the pruned model.')
    # gradient_path
    parser.add_argument("--gradient_path", type=str, default=None, help="Path to save the gradient.")
    parser.add_argument("--json_tree", type=str, default="data/best_tree.json", help="Path to load the json tree.")
    parser.add_argument("--eval_zero_shot", action="store_true")

    # ========== 新增GSM8K评估参数 ==========
    parser.add_argument("--eval_gsm8k", action="store_true",
                        help="Evaluate on GSM8K dataset with 8-shot Chain-of-Thought")
    parser.add_argument("--gsm8k_fewshot", type=int, default=8,
                        help="Number of few-shot examples for GSM8K (default: 8, as in Pruner-Zero paper)")

    # OWL相关参数
    parser.add_argument("--Hyper_m", type=float, default=5,
                        help="OWL outlier threshold multiplier")
    parser.add_argument("--Lamda", type=float, default=0.08,
                        help="OWL lambda for sparsity adjustment")

    # ========== 新增RIA相关参数 ==========
    parser.add_argument("--a", type=float, default=0.5,
                        help="RIA: exponent for activation scaling (default: 0.5)")
    parser.add_argument("--per_outneuron", action="store_true",
                        help="RIA: pruning per output neuron (Wanda's tactic)")

    # 离线评估相关参数
    parser.add_argument('--offline', action="store_true", help="Use offline mode for evaluation")
    parser.add_argument('--local_datasets_path', type=str, default=None,
                        help='Local datasets path for offline evaluation')

    args = parser.parse_args()

    # Setting seeds for reproducibility
    np.random.seed(args.seed)
    torch.random.manual_seed(args.seed)

    # Handling n:m sparsity
    prune_n, prune_m = 0, 0
    if args.sparsity_type != "unstructured":
        assert args.sparsity_ratio == 0.5, "sparsity ratio must be 0.5 for structured N:M sparsity"
        prune_n, prune_m = map(int, args.sparsity_type.split(":"))

    model_name = args.model.split("/")[-1]
    print(f"loading llm model {args.model}")
    model = get_llm(args.model, args.cache_dir)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)

    device = torch.device("cuda:0")
    model_name_lower = args.model.lower()
    if "30b" in model_name_lower or "65b" in model_name_lower or "70b" in model_name_lower or "33b" in model_name_lower:
        device = model.hf_device_map["lm_head"]
        print(f"Large model detected, lm_head device: {device}")
        torch.cuda.empty_cache()
        for i in range(torch.cuda.device_count()):
            print(f"GPU {i} memory: {torch.cuda.get_device_properties(i).total_memory / 1e9:.1f} GB")
    else:
        print("Using single GPU")
    print("use device ", device)

    start_time = time.time()
    if args.sparsity_ratio != 0:
        print("pruning starts")
        print(f"Method: {args.prune_method}, Sparsity: {args.sparsity_ratio}")

        if args.prune_method == "wanda":
            prune_wanda(args, model, tokenizer, device, prune_n=prune_n, prune_m=prune_m)
        elif args.prune_method == "magnitude":
            prune_magnitude(args, model, tokenizer, device, prune_n=prune_n, prune_m=prune_m)
        elif args.prune_method == "sparsegpt":
            prune_sparsegpt(args, model, tokenizer, device, prune_n=prune_n, prune_m=prune_m)
        elif "ablate" in args.prune_method:
            prune_ablate(args, model, tokenizer, device, prune_n=prune_n, prune_m=prune_m)
        elif args.prune_method == "TSP":
            engine = GPTree.load_tree(args.json_tree)
            prune_TSP(args, model, tokenizer, device, prune_n=prune_n, prune_m=prune_m, engine=engine)
        elif "pruner-zero" in args.prune_method:
            engine = GPTree.load_tree(args.json_tree)
            prune_pruner_zero(args, model, tokenizer, device, prune_n=prune_n, prune_m=prune_m, engine=engine)
        # ========== 新增RIA方法调用 ==========
        elif args.prune_method == "ria":
            print(f"RIA参数: a={args.a}, per_outneuron={args.per_outneuron}")
            prune_ria(args, model, tokenizer, device, prune_n=prune_n, prune_m=prune_m)
        elif args.prune_method == "ria-owl":
            print(f"RIA-OWL参数: a={args.a}, Hyper_m={args.Hyper_m}, Lamda={args.Lamda}")
            prune_ria_owl(args, model, tokenizer, device, prune_n=prune_n, prune_m=prune_m)

    end_time = time.time()
    print("pruning time: ", end_time - start_time)

    ################################################################
    print("*" * 30)
    sparsity_ratio = check_sparsity(model)
    print(f"sparsity sanity check {sparsity_ratio:.4f}")
    print("*" * 30)
    ################################################################
    ppl_test = eval_ppl(args, model, tokenizer, device)
    print(f"wikitext perplexity {ppl_test}")

    # 保存困惑度结果
    if args.save:
        if not os.path.exists(args.save):
            os.makedirs(args.save)
        save_filepath = os.path.join(args.save, f"log_{args.prune_method}.txt")
        with open(save_filepath, "a+") as f:
            result_data = {
                'method': args.prune_method,
                'actual_sparsity': f"{sparsity_ratio:.4f}",
                'ppl_test': f"{ppl_test:.4f}",
                'num_samples': str(args.nsamples),
                'sparsity_ratio': f"{args.sparsity_ratio:.4f}",
                'sparsity_type': args.sparsity_type,
                'seed': str(args.seed)
            }

            # 添加OWL特定参数
            if hasattr(args, 'Hyper_m'):
                result_data['Hyper_m'] = str(args.Hyper_m)
            if hasattr(args, 'Lamda'):
                result_data['Lamda'] = str(args.Lamda)

            # ========== 新增RIA特定参数 ==========
            if args.prune_method in ["ria", "ria-owl"]:
                result_data['a'] = str(args.a)
                result_data['per_outneuron'] = str(args.per_outneuron)

            print("\t".join(result_data.keys()), file=f, flush=True)
            print("\t".join(result_data.values()), file=f, flush=True)

    # ==================== 零样本评估或GSM8K评估 ====================
    if args.eval_zero_shot or args.eval_gsm8k:
        temp_model_path = None
        try:
            if args.save_model:
                model_path_for_eval = args.save_model
                print(f"Saving pruned model to specified path: {model_path_for_eval}")
                if not os.path.exists(model_path_for_eval):
                    os.makedirs(model_path_for_eval)
            else:
                temp_model_path = tempfile.mkdtemp(prefix="pruned_model_")
                model_path_for_eval = temp_model_path
                print(f"Saving pruned model to temporary path: {model_path_for_eval}")

            model.save_pretrained(model_path_for_eval)
            tokenizer.save_pretrained(model_path_for_eval)
            print("Pruned model saved successfully!")

            del model
            import gc
            gc.collect()
            torch.cuda.empty_cache()

            # ========== 零样本评估 ==========
            if args.eval_zero_shot:
                print("Starting zero-shot evaluation on pruned model...")

                task_list = ["boolq", "rte", "hellaswag", "arc_challenge", "arc_easy", "winogrande", "openbookqa"]
                num_shot = 0

                results = eval_zero_shot(
                    model_path_for_eval,
                    task_list,
                    num_shot,
                    use_accelerate=True,
                    offline=args.offline,
                    local_datasets_path=args.local_datasets_path
                )

                print("Zero-shot evaluation results:")
                print(results)

                if args.save and results.get("status") == "success":
                    save_filepath = os.path.join(args.save, f"log_{args.prune_method}.txt")
                    with open(save_filepath, "a") as f:
                        scores = results.get("scores", {})
                        score_str = "\t".join([
                            f"{task}:{scores.get(task, 'N/A'):.4f}" if isinstance(scores.get(task), (int, float))
                            else f"{task}:{scores.get(task, 'N/A')}"
                            for task in task_list
                        ])
                        print(f"zero_shot_results\t{score_str}", file=f, flush=True)

                    json_filepath = os.path.join(args.save, f"log_lm_eval_{args.prune_method}.json")
                    results_json = json.dumps(results, indent=4)
                    with open(json_filepath, "w") as file:
                        file.write(results_json)
                    print(f"JSON results saved to {json_filepath}")

            # ========== GSM8K评估 ==========
            if args.eval_gsm8k:
                print("\n" + "=" * 60)
                print("Starting GSM8K evaluation on pruned model...")
                print(f"Using {args.gsm8k_fewshot}-shot Chain-of-Thought")
                print("=" * 60)

                gsm8k_results = eval_gsm8k(
                    model_path_for_eval,
                    num_fewshot=args.gsm8k_fewshot,
                    offline=args.offline,
                    local_datasets_path=args.local_datasets_path
                )

                print("\nGSM8K evaluation results:")
                print(gsm8k_results)

                # 保存GSM8K结果
                if args.save and gsm8k_results.get("status") == "success":
                    save_filepath = os.path.join(args.save, f"log_{args.prune_method}.txt")
                    with open(save_filepath, "a") as f:
                        gsm8k_acc = gsm8k_results.get("gsm8k_accuracy", "N/A")
                        if isinstance(gsm8k_acc, (int, float)):
                            print(f"gsm8k_accuracy\t{gsm8k_acc:.4f}", file=f, flush=True)
                        else:
                            print(f"gsm8k_accuracy\t{gsm8k_acc}", file=f, flush=True)

                    # 保存完整JSON结果
                    json_filepath = os.path.join(args.save, f"log_gsm8k_{args.prune_method}.json")
                    results_json = json.dumps(gsm8k_results, indent=4)
                    with open(json_filepath, "w") as file:
                        file.write(results_json)
                    print(f"GSM8K JSON results saved to {json_filepath}")

        except Exception as e:
            print(f"Error during evaluation: {e}")
            import traceback
            traceback.print_exc()

        finally:
            if temp_model_path and os.path.exists(temp_model_path):
                try:
                    shutil.rmtree(temp_model_path)
                    print(f"Cleaned up temporary directory: {temp_model_path}")
                except Exception as e:
                    print(f"Warning: Failed to clean up temporary directory {temp_model_path}: {e}")

    else:
        if args.save_model:
            print(f"Saving pruned model to: {args.save_model}")
            if not os.path.exists(args.save_model):
                os.makedirs(args.save_model)
            model.save_pretrained(args.save_model)
            tokenizer.save_pretrained(args.save_model)

        import gc
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()