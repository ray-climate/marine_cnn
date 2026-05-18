#!/bin/bash
#SBATCH --partition=orchid
#SBATCH --account=orchid
#SBATCH --qos=orchid
#SBATCH --job-name=marine_predict
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4

set -eo pipefail

# Setup
cd /gws/nopw/j04/gbov/marine_cnn
mkdir -p slurm_logs

# Conda
set +u
source /home/users/ruisong/mambaforge_new/etc/profile.d/conda.sh
conda activate base

# Add conda lib (for GDAL's libstdc++) and nvidia pip package libs (for CUDA)
NVIDIA_LD_PATHS=$(find "${CONDA_PREFIX}/lib/python3.8/site-packages/nvidia" -type d -name lib 2>/dev/null | tr '\n' ':')
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${NVIDIA_LD_PATHS}${LD_LIBRARY_PATH:-}"

# Configurable via environment variables
CHECKPOINT=${CHECKPOINT:-experiments/exp_v3_resnet34/checkpoints/best.h5}
CONFIG_PATH=${CONFIG_PATH:-configs/experiments/exp_v3_resnet34.yaml}
RAW_DIR=${RAW_DIR:-data/predict}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/predictions_full/exp_v3_resnet34}
STRIDE=${STRIDE:-128}
THRESHOLD=${THRESHOLD:-0.5}
BATCH_SIZE=${BATCH_SIZE:-16}

echo "============================================================"
echo "Checkpoint    : $CHECKPOINT"
echo "Config        : $CONFIG_PATH"
echo "Raw dir       : $RAW_DIR"
echo "Output dir    : $OUTPUT_DIR"
echo "Stride        : $STRIDE"
echo "Threshold     : $THRESHOLD"
echo "Batch size    : $BATCH_SIZE"
echo "Job ID        : ${SLURM_JOB_ID:-not_assigned}"
echo "Node          : ${SLURM_NODELIST:-unknown}"
echo "============================================================"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

PYTHONPATH=src python scripts/predict_scene.py \
    --checkpoint "$CHECKPOINT" \
    --config "$CONFIG_PATH" \
    --raw-dir "$RAW_DIR" \
    --output "$OUTPUT_DIR" \
    --stride "$STRIDE" \
    --batch-size "$BATCH_SIZE" \
    --threshold "$THRESHOLD"

echo "============================================================"
echo "Prediction complete. Syncing to Google Drive..."
echo "============================================================"
rclone copy "$OUTPUT_DIR" "google:marine_cnn/predictions_full/$(basename "$OUTPUT_DIR")" --progress

echo "Done."
