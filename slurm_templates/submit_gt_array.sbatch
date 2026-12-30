#!/bin/bash
#SBATCH --job-name=gt_rec_arr
#SBATCH --partition=64c512g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --array=0-2
#SBATCH --time=01:00:00
#SBATCH --output=/dssg/home/acct-USER/USER/WULab/Lifespan_GEC/validity_checks/gt_arr_%A_%a.out
#SBATCH --error=/dssg/home/acct-USER/USER/WULab/Lifespan_GEC/validity_checks/gt_arr_%A_%a.err

source ~/.bashrc
conda activate hopf_env
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE

cd ~/WULab/Lifespan_GEC/validity_checks
python3 -u run_siyuan_ground_truth_recovery.py --shard_id ${SLURM_ARRAY_TASK_ID} --n_shards 3
