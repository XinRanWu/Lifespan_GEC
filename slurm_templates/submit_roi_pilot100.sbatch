#!/bin/bash
#SBATCH --job-name=roi_100
#SBATCH --partition=64c512g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=05:00:00
#SBATCH --output=roi100_%j.out
#SBATCH --error=roi100_%j.err
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$HOME/WULab/Lifespan_GEC/virtual_roi_pilot20"
"$HOME/.conda/envs/hopf_env/bin/python" -u run_roi_pilot100.py
