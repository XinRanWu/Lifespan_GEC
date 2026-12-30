#!/bin/bash
#SBATCH --job-name=fig8_v2
#SBATCH --partition=64c512g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=01:30:00
#SBATCH --output=fig8_v2_%j.out
#SBATCH --error=fig8_v2_%j.err
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$HOME/WULab/Lifespan_GEC/fig8_intervention"
"$HOME/.conda/envs/hopf_env/bin/python" -u run_fig8_intervention_200.py
"$HOME/.conda/envs/hopf_env/bin/python" -u run_fig8_lifestyle_blk28_siyuan.py
