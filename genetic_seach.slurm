#!/bin/sh
#SBATCH -J genetic_metric_search
#SBATCH -o log/%j.out.txt
#SBATCH -e log/%j.err.txt
#SBATCH --partition=gpu-a40
#SBATCH --nodes=3
#SBATCH --ntasks=3
#SBATCH --ntasks-per-node=24
#SBATCH --gres=gpu:2
#source activate pruner_zero

# 运行遗传算法
python experiments/run_ga_search.py     --experiment-name owl_ga     --use-owl     --hyper-m 5.0     --lamda 0.08
