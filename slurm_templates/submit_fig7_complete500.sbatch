#!/bin/bash
#SBATCH --job-name=fig7_c500
#SBATCH --partition=64c512g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=02:30:00
#SBATCH --output=fig7_c500_%j.out
#SBATCH --error=fig7_c500_%j.err
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$HOME/WULab/Lifespan_GEC/fig7_ablation"
"$HOME/.conda/envs/hopf_env/bin/python" -u run_fig7_complete500_clean.py
