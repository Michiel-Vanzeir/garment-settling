#!/bin/bash
# One capture run on a GPU node: run_job.sh <catvton|ootd|idm> <pair> <person> <cloth>
set -euo pipefail
MODEL="$1"; PAIR="$2"; PERSON="$3"; CLOTH="$4"
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ROOT"
export HF_HUB_OFFLINE=1  # execute nodes may have no internet

case "$MODEL" in
  catvton) PY="$VENV_CATVTON/bin/python" ;;
  ootd)    PY="$VENV_OOTD/bin/python" ;;
  idm)     PY="$VENV_IDM/bin/python" ;;
  *) echo "unknown model $MODEL" >&2; exit 1 ;;
esac

echo "host $(hostname), run ${MODEL}_$PAIR"
# some nodes advertise a GPU that torch cannot use, fail early there so the retry lands elsewhere
"$PY" -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
"$PY" "capture/$MODEL.py" "$PAIR" "$PERSON" "$CLOTH"
