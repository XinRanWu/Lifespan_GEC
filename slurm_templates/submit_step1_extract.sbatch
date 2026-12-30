#!/usr/bin/env bash
#SBATCH --job-name=ukb_step1_extract
#SBATCH --partition=64c512g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=/dssg/home/acct-USER/USER/WULab/Lifespan_GEC/outputs/full_cohort_fbc376/logs/step1_extract_%j.out
#SBATCH --error=/dssg/home/acct-USER/USER/WULab/Lifespan_GEC/outputs/full_cohort_fbc376/logs/step1_extract_%j.err

set -euo pipefail

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE

echo "=== Step 1 Full-Cohort Extraction Job ${SLURM_JOB_ID:-local} on $(hostname) at $(date -Is) ==="

/dssg/home/acct-USER/USER/.conda/envs/hopf_env/bin/python -u \
    /dssg/home/acct-USER/USER/WULab/Lifespan_GEC/production/extract_full_cohort_step1.py \
    --workers 16

echo "=== Finished at $(date -Is) ==="
