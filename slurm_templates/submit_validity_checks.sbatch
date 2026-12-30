#!/bin/bash
#SBATCH --job-name=gec_validity
#SBATCH --partition=64c512g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=01:00:00
#SBATCH --output=/dssg/home/acct-USER/USER/WULab/Lifespan_GEC/validity_checks/gec_validity_%j.out
#SBATCH --error=/dssg/home/acct-USER/USER/WULab/Lifespan_GEC/validity_checks/gec_validity_%j.err

source ~/.bashrc
conda activate hopf_env

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE

cd ~/WULab/Lifespan_GEC/validity_checks
echo "=== [1/2] Repeat-2494 lag-1 FC & freq extraction ==="
python3 -u run_siyuan_repeat2494_lag1.py
echo "=== [2/2] Ground-Truth Recovery & PureCoop False-Negative Audit ==="
python3 -u run_siyuan_ground_truth_recovery.py
echo "=== ALL DONE ==="
