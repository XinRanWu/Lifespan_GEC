#!/bin/bash
#SBATCH --job-name=ukb_fig7_abl500
#SBATCH --partition=64c512g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=01:30:00
#SBATCH --output=/dssg/home/acct-USER/USER/WULab/Lifespan_GEC/fig7_ablation/slurm_%j.out
#SBATCH --error=/dssg/home/acct-USER/USER/WULab/Lifespan_GEC/fig7_ablation/slurm_%j.err

source ~/.bashrc
conda activate hopf_env
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python3 -u ~/WULab/Lifespan_GEC/fig7_ablation/run_fig7_ablation_500.py
