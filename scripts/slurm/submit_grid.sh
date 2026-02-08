#!/bin/bash
# Submit the curated 8-run experiment grid to Slurm with clear bookkeeping.
#
# Usage:
#   ./scripts/slurm/submit_grid.sh            # submit all runs
#   DRY_RUN=1 ./scripts/slurm/submit_grid.sh  # print commands only
#
# The script appends metadata to experiments/runs.csv so results can be
# cross-referenced with Slurm job IDs the next morning.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
RUN_LOG="$REPO_DIR/experiments/runs.csv"
SLURM_SCRIPT="$REPO_DIR/scripts/slurm/train_gpu.sh"
EXTRA_ARGS=${EXTRA_ARGS:--v}
DRY_RUN=${DRY_RUN:-0}

if ! command -v sbatch >/dev/null 2>&1; then
  echo "sbatch command not found in PATH. Load Slurm module before running." >&2
  exit 1
fi

cd "$REPO_DIR"
mkdir -p slurm_logs

if [[ ! -f "$RUN_LOG" ]]; then
  printf "timestamp,exp_id,config,seed,slurm_job_id,description\n" >"$RUN_LOG"
fi

# exp_id,config_path,seed,description
GRID=$(cat <<'EOF'
exp_v3_resnet18,configs/experiments/exp_v3_resnet18.yaml,42,"15ch ResNet18 baseline"
exp_v3_seresnet18,configs/experiments/exp_v3_seresnet18.yaml,42,"15ch SE-ResNet18 attention"
exp_v3_resnet34,configs/experiments/exp_v3_resnet34.yaml,42,"15ch ResNet34 deeper encoder"
exp_v3_seresnet34,configs/experiments/exp_v3_seresnet34.yaml,42,"15ch SE-ResNet34 deeper+attention"
exp_v3_efficientnetb0,configs/experiments/exp_v3_efficientnetb0.yaml,42,"15ch EfficientNet-B0 small"
exp_v3_efficientnetb1,configs/experiments/exp_v3_efficientnetb1.yaml,42,"15ch EfficientNet-B1 medium"
exp_v3_efficientnetb2,configs/experiments/exp_v3_efficientnetb2.yaml,42,"15ch EfficientNet-B2 larger"
exp_v3_densenet121,configs/experiments/exp_v3_densenet121.yaml,42,"15ch DenseNet121 dense connections"
EOF
)

echo "Submitting experiment grid (DRY_RUN=$DRY_RUN)..."
echo

while IFS=, read -r EXP_ID CONFIG SEED DESC; do
  # Skip empty lines
  if [[ -z "${EXP_ID// }" ]]; then
    continue
  fi

  # Remove quotation marks around descriptions (kept to protect commas)
  DESC=${DESC%\"}
  DESC=${DESC#\"}

  if [[ ! -f "$CONFIG" ]]; then
    echo "Config not found for $EXP_ID: $CONFIG" >&2
    exit 1
  fi

  CMD=(env "EXP_ID=${EXP_ID}" "CONFIG_PATH=${CONFIG}" "EXTRA_ARGS=${EXTRA_ARGS}" sbatch "--job-name=${EXP_ID}" "$SLURM_SCRIPT")

  if [[ "$DRY_RUN" == "1" ]]; then
    echo "[DRY RUN] ${CMD[*]}"
    JOB_ID="dry-run"
  else
    SUBMIT_OUTPUT="$("${CMD[@]}")"
    echo "$SUBMIT_OUTPUT"
    JOB_ID=$(echo "$SUBMIT_OUTPUT" | awk '{print $4}')
  fi

  TIMESTAMP=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
  printf "%s,%s,%s,%s,%s,%s\n" "$TIMESTAMP" "$EXP_ID" "$CONFIG" "$SEED" "$JOB_ID" "$DESC" >>"$RUN_LOG"
done <<<"$GRID"

echo
echo "Run metadata appended to $RUN_LOG"
