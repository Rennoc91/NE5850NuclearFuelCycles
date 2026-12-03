#!/bin/bash
#SBATCH -p short
#SBATCH --job-name=triso_burnup
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=40
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%j.out

cd /ceph/home/skou7625.ui/NE5850/Project
hostname

source /ceph/home/skou7625.ui/.miniconda3/bin/activate
conda activate openmc

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

START=$(date +%s)
python3 triso_matrix.py
echo "Run time: $(($(date +%s) - START)) seconds"
echo "*--done--*"
