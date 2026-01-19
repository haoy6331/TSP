#!/bin/sh
#SBATCH -J gradient_computation_llama2-70b
#SBATCH -o log/%j.out.txt
#SBATCH -e log/%j.err.txt
#SBATCH --partition=gpu-l20
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=56
#SBATCH --gres=gpu:7
#source activate pruner_zero

CUDA_VISIBLE_DEVICES=0,1,2,3 python lib/gradient_computation.py   --model /groups/public_cluster/home/yh114/workdir/DSnoT/models/Llama-3.1-8B  --llama_version 3   --nsamples 128     --seqlen 4096     --scale 100     --enable_checkpointing