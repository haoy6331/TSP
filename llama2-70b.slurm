#!/bin/sh
#SBATCH -J llama1-65b(sparsegpt-0.5)
#SBATCH -o log/%j.out.txt
#SBATCH -e log/%j.err.txt
#SBATCH --partition=gpu-l20
#SBATCH --nodes=1
#SBATCH --ntasks=64
#SBATCH --ntasks-per-node=64
#SBATCH --gres=gpu:8
#source activate pruner_zero

bash llama-65b.sh 0,1,2,3,4,5,6,7 0.5