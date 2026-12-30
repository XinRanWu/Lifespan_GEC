#!/bin/bash
#SBATCH --job-name=aeff_ctrl
#SBATCH --partition=64c512g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=00:45:00
#SBATCH --output=aeff_ctrl_%j.out
#SBATCH --error=aeff_ctrl_%j.err
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$HOME/WULab/Lifespan_GEC/aeff_decoupling_control"
cd "$HOME/WULab/Lifespan_GEC/aeff_decoupling_control"
"$HOME/.conda/envs/hopf_env/bin/python" -u run_hopf_aeff_decoupling_control.py
