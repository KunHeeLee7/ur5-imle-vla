#!/usr/bin/env bash
# Run droid_ur5_confirm_each_step.py with the lab defaults and save a log.
# Usage: ./run_droid_ur5.sh <log_tag> [extra args passed to the script...]
#   e.g. ./run_droid_ur5.sh brown_monkey_grip05 --prompt "Pick up the brown monkey." --grip-close-threshold 0.5 --execute --auto
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")"
tag="${1:?log tag required}"; shift
source ~/miniconda3/etc/profile.d/conda.sh
conda activate imle-vla-droid
export CUDA_VISIBLE_DEVICES=${GPU:-0}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
log="droid_${tag}_$(date +%Y%m%d_%H%M%S).log"
echo "Log: $PWD/$log"
python -u droid_ur5_confirm_each_step.py \
  --start-reference droid_ur5_start_reference_yaw_m90.json --frame-yaw-deg -90 "$@" 2>&1 | tee "$log"
