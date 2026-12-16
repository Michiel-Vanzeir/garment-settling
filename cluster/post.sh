#!/bin/bash
# DAGMan POST script: post.sh <exit code> <retry> <max retries>
# A failed run counts as failed while retries are left and as done afterwards,
# so one run that keeps failing does not block the analysis.
if [ "$1" != 0 ] && [ "$2" -lt "$3" ]; then
  exit 1
fi
exit 0
