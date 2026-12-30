#!/bin/bash
#SBATCH --job-name=fig7_hoBA
#SBATCH --partition=64c512g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=00:45:00
#SBATCH --output=fig7_hoBA_%j.out
#SBATCH --error=fig7_hoBA_%j.err
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$HOME/WULab/Lifespan_GEC/fig7_ablation"
"$HOME/.conda/envs/hopf_env/bin/python" -u run_fig7_heldout_brainage.py
