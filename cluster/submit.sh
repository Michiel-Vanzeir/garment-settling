#!/bin/bash
# Submit every (model, pair) run and the analysis as one HTCondor DAG.
#
#   bash cluster/submit.sh
#   MODELS="idm" bash cluster/submit.sh     # some of the models
#
# Runs that already have a run_config.json are skipped, so resubmitting after a
# failure only redoes what is missing.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
cd "$ROOT/cluster"

MODELS="${MODELS:-catvton ootd idm}"
# minimum GPU memory in MB and job RAM. IDM-VTON is SDXL-sized and needs a 24 GB card.
declare -A GPUMEM=([catvton]=7500 [ootd]=7500 [idm]=23000)
declare -A MEM=([catvton]=16GB [ootd]=24GB [idm]=40GB)

# a second DAGMan on the same DAG file exits at once, so wait for the first to finish
if condor_q "$USER" -constraint 'JobUniverse == 7' -af Args 2>/dev/null | grep -q trajectories.dag; then
  echo "a DAG is still running, see condor_q -dag -nobatch" >&2
  exit 1
fi

mkdir -p logs
DAG=trajectories.dag
: > "$DAG"
nodes=()
while read -r pair _ person cloth; do
  [[ -z "$pair" || "$pair" == \#* ]] && continue
  for model in $MODELS; do
    [ -f "$ROOT/outputs/${model}_$pair/run_config.json" ] && continue
    node="${model}_$pair"
    cat >> "$DAG" <<END
JOB $node vton.sub
VARS $node model="$model" pair="$pair" person="$person" cloth="$cloth" gpumem="${GPUMEM[$model]}" mem="${MEM[$model]}"
RETRY $node 2
SCRIPT POST $node post.sh \$RETURN \$RETRY 2
END
    nodes+=("$node")
  done
done < ../pairs.txt

echo "JOB analyze analyze.sub" >> "$DAG"
[ ${#nodes[@]} -gt 0 ] && echo "PARENT ${nodes[*]} CHILD analyze" >> "$DAG"
echo "${#nodes[@]} runs to do"
condor_submit_dag -f "$DAG"
