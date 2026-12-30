#!/bin/bash
#SBATCH --job-name=schaefer200_500
#SBATCH --partition=64c512g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --time=00:45:00
#SBATCH --output=/dssg/home/acct-USER/USER/WULab/Lifespan_GEC/schaefer200_rep/s200_%j.out
#SBATCH --error=/dssg/home/acct-USER/USER/WULab/Lifespan_GEC/schaefer200_rep/s200_%j.err

source ~/.bashrc
conda activate hopf_env
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export HDF5_USE_FILE_LOCKING=FALSE

cd ~/WULab/Lifespan_GEC/schaefer200_rep
python3 -u run_schaefer200_replication_500.py
