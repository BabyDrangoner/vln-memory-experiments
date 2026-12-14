#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source "$HOME/projects/memoir-launch-20261116/activate.sh"
export MEMOIR_DATASETS="$HOME/projects/Memoir/datasets" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0 ROUTE_RUN=$(basename "$PWD")
test "$(df -B1 --output=avail /mnt/e|tail -1)" -gt 1200000000
python -u "$@"
