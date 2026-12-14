#!/usr/bin/env bash
set -euo pipefail
python3 diagnostic.py
bash go.sh drive.py discovery discovery 0 6 0
bash go.sh drive.py confirm confirm 0 6 0
