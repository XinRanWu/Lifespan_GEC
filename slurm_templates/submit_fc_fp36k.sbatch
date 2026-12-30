#!/usr/bin/env bash
#SBATCH --job-name=ukb_fc_fp36k
#SBATCH --partition=64c512g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:20:00
#SBATCH --output=/dssg/home/acct-USER/USER/WULab/Lifespan_GEC/outputs/full_cohort_fbc376/logs/fc_fp36k_%j.out
#SBATCH --error=/dssg/home/acct-USER/USER/WULab/Lifespan_GEC/outputs/full_cohort_fbc376/logs/fc_fp36k_%j.err

set -euo pipefail
export OMP_NUM_THREADS=16
export OPENBLAS_NUM_THREADS=16
export MKL_NUM_THREADS=16

/dssg/home/acct-USER/USER/.conda/envs/hopf_env/bin/python -u \
    /dssg/home/acct-USER/USER/WULab/Lifespan_GEC/production/run_baseline_fc_fingerprint.py
