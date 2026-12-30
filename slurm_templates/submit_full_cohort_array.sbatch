#!/usr/bin/env bash
#SBATCH --job-name=ukb_gec_fc
#SBATCH --partition=64c512g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=08:00:00
#SBATCH --output=/dssg/home/acct-USER/USER/WULab/Lifespan_GEC/outputs/full_cohort_fbc376/logs/slurm_%A_%a.out
#SBATCH --error=/dssg/home/acct-USER/USER/WULab/Lifespan_GEC/outputs/full_cohort_fbc376/logs/slurm_%A_%a.err

set -euo pipefail

INSTANCE="${INSTANCE:-2}"
SHARD_SIZE="${SHARD_SIZE:-250}"
BASE="/dssg/home/acct-USER/USER/WULab/Lifespan_GEC"
PROD="$BASE/production"
OUT="$BASE/outputs/full_cohort_fbc376/inst${INSTANCE}"
mkdir -p "$OUT" "$BASE/outputs/full_cohort_fbc376/logs"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "=== Array Job ${SLURM_ARRAY_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0} (Inst=${INSTANCE}, ShardSize=${SHARD_SIZE}) on $(hostname) at $(date -Is) ==="

/dssg/home/acct-USER/USER/.conda/envs/hopf_env/bin/python -u "$PROD/run_full_cohort_shard.py" \
    --instance "$INSTANCE" \
    --cohort_csv "$PROD/qc_eids_inst${INSTANCE}.csv" \
    --out_dir "$OUT" \
    --shard_id "${SLURM_ARRAY_TASK_ID:-0}" \
    --shard_size "$SHARD_SIZE" \
    --workers "${SLURM_CPUS_PER_TASK:-64}"

echo "=== Finished at $(date -Is) ==="
