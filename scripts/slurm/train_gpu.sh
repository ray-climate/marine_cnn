#!/bin/bash
#SBATCH --partition=orchid
#SBATCH --account=orchid
#SBATCH --qos=orchid
#SBATCH --job-name=marine_cnn
#SBATCH -o %j.out
#SBATCH -e %j.err
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8

# Setup
cd /gws/nopw/j04/gbov/marine_cnn
source /home/users/ruisong/mambaforge_new/etc/profile.d/conda.sh
conda activate base

# GPU info
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Train
python scripts/train.py --config configs/train.yaml -v
