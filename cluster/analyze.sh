#!/bin/bash
# All analysis steps over the finished runs. CPU only, also runs by hand.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ROOT"
PY="$VENV_CATVTON/bin/python"
mkdir -p results

"$PY" analysis/score_runs.py --jobs 4
"$PY" analysis/stats.py > results/stats.txt
"$PY" analysis/masks.py --jobs 4 > results/masks.txt
"$PY" analysis/validate_axes.py
"$PY" analysis/figures.py
