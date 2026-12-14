#!/usr/bin/env bash
set -euo pipefail
mode=$1
test "$mode" = exclusive || test "$mode" = shuffle
for i in $(seq 1 90); do
    if [ -s ../fit1/fit/frozen.json ]; then break; fi
    sleep 2
done
python3 live.py "../fit1/fit/$mode.json"
bash go.sh drive.py confirm confirm 0 6 0
bash go.sh drive.py discovery discovery 0 6 0
