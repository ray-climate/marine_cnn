#!/bin/bash
#SBATCH --partition=orchid
#SBATCH --account=orchid
#SBATCH --qos=orchid
#SBATCH --job-name=marine_cnn
#SBATCH -o slurm_logs/%x_%j.out
#SBATCH -e slurm_logs/%x_%j.err
#SBATCH --time=24:00:00
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8

set -eo pipefail

# Setup
cd /gws/nopw/j04/gbov/marine_cnn
mkdir -p slurm_logs

# Conda activation scripts expect nounset to be disabled
set +u
source /home/users/ruisong/mambaforge_new/etc/profile.d/conda.sh
conda activate base
# Leave nounset disabled to avoid conda deactivate errors

# Add conda lib and nvidia pip package libs for GPU support
NVIDIA_LD_PATHS=$(find "${CONDA_PREFIX}/lib/python3.8/site-packages/nvidia" -type d -name lib 2>/dev/null | tr '\n' ':')
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${NVIDIA_LD_PATHS}${LD_LIBRARY_PATH:-}"

EXP_ID=${EXP_ID:-manual}
CONFIG_PATH=${CONFIG_PATH:-configs/train.yaml}
EXTRA_ARGS=${EXTRA_ARGS:-"-v"}

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "Config not found: $CONFIG_PATH" >&2
  exit 1
fi

echo "============================================================"
echo "Experiment ID : $EXP_ID"
echo "Config        : $CONFIG_PATH"
echo "Extra args    : $EXTRA_ARGS"
echo "Job ID        : ${SLURM_JOB_ID:-not_assigned}"
echo "Node          : ${SLURM_NODELIST:-unknown}"
echo "============================================================"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python scripts/train.py --experiment "$EXP_ID" --config "$CONFIG_PATH" $EXTRA_ARGS
