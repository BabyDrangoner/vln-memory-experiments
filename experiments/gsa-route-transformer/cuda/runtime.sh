#!/usr/bin/env bash
# Source the existing verified 4060 runtime. No installation or mount changes.
set -eo pipefail
P="${GSA_PROJECTS:-$HOME/projects}"
export X="${GSA_RUNTIME:-$HOME/memoir-disk-20261116/runs/rt-gsa-4060-20261223}"
export Y="$P/gsa-rt-opt-20261224" Z="$P/gsa-rt-ablate-20261224"
export F="$P/gsa-rt-forks-20261225" A="$P/gsa-rt-farstop-20261225"
here="$(pwd)"
cd "$X"
source activate.sh
cd "$here"
export PYTHONPATH="$A/code:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1
