#!/usr/bin/env bash
# Run with the original GSA environment active. Results must be on WSL ext4.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out="${1:?select a separate absolute experiment directory}"
[[ "$out" == /* ]]
mkdir -p "$out"/{runs,logs}
exec 9>"$out/pair.lock"
flock -n 9
trap 'echo "failed at $LINENO" >"$out/pair.status"' ERR
echo shared >"$out/pair.status"
python -u "$here/refit.py" --out "$out/runs/shared" --branch shared --end 256 >"$out/logs/shared.log" 2>&1
base="$out/runs/shared/step-00256"
digest=$(python -c "import json,sys; print(json.load(open(sys.argv[1]))['sha256'])" "$base.json")
for arm in frozen adapt; do
    echo "$arm" >"$out/pair.status"
    python -u "$here/refit.py" --out "$out/runs/$arm" --branch "$arm" \
        --fork "$base.pt" --sha "$digest" --end 512 >"$out/logs/$arm.log" 2>&1
done
echo complete >"$out/pair.status"
