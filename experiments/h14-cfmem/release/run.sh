#!/usr/bin/env bash
# Run exactly one preregistered evaluation in an isolated WSL process.
set -euo pipefail
run_root=$(cd "$(dirname "$0")" && pwd)
cd "$run_root"
mkdir -p control
exec 8>control/run.lock
flock -n 8 || exit 0
exec 9>"$HOME/runs/h14-counter-20261213/gpu-experiment.lock"
flock 9
test -s access/registration.json
test "$(df -B1 --output=avail /mnt/e|tail -1)" -gt 1200000000
run_id=$(python3 -c 'import json; print(json.load(open("access/registration.json"))["access_id"])')
if [[ -f control/done.exit ]]; then exit "$(cat control/done.exit)"; fi
test ! -e "result/$run_id" && test ! -e control/evaluate.log || exit 2
source "$HOME/projects/memoir-launch-20261116/activate.sh"
export MEMOIR_DATASETS="$HOME/projects/Memoir/datasets"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
rc=0
python -P -u evaluate.py --bundle bundle --output "result/$run_id" --receipt access/registration.json >control/evaluate.log 2>&1 || rc=$?
echo "$rc" >control/exit.tmp
mv control/exit.tmp control/done.exit
exit "$rc"
