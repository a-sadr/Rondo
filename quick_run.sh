#!/usr/bin/env bash
# Install requirements, then run the short experiment script.
# Extra arguments are forwarded, for example:
#   ./quick_run.sh --total-steps 96
set -euo pipefail
cd "$(dirname "$0")"
python3 -m pip install -r requirements.txt
export PYTHONPATH="${PWD}${PYTHONPATH:+:$PYTHONPATH}"
python3 experiments/run_smoke.py "$@"
