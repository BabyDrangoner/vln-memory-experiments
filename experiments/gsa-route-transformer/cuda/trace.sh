#!/usr/bin/env bash
# Call after sourcing runtime.sh. Capture only the last step.
set -euo pipefail
: "${NSYS:=nsys}"
here="$(cd "$(dirname "$0")" && pwd)"
out="$1"
layout="$2"
steps="${3:-5}"
test ! -e "$out"
test ! -e "$out.sqlite"
export TMPDIR=/dev/shm
"$NSYS" profile --sample=none --cpuctxsw=none --trace=cuda --capture-range=cudaProfilerApi \
    --capture-range-end=stop --cuda-graph-trace=node --export=sqlite -o "$out" \
    python -Bu "$here/bench.py" "$out" --mode kernels --layout "$layout" --steps "$steps"
