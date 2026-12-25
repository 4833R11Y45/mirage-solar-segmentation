#!/bin/bash
# mirage_predict_arm.sh <arm> <weights.cact> <processes> [mirage_predict.py args]
# The full benchmark order for one arm: predict val, choose the presence area on val, then predict test and test_full
# with unchanged settings, then score. Resumable. Needs SOLAR_WORK; PYTHON selects the interpreter (default: python).
# One engine thread per process: several multi-threaded engine processes spin on each other and get much slower.
set -euo pipefail
cd "$(dirname "$0")/.."; : "${SOLAR_WORK:?set SOLAR_WORK to the work directory}"
ARM=$1 CACT=$2 N=$3; shift 3; PY=${PYTHON:-python}; LOG=$SOLAR_WORK/mirage/logs; mkdir -p "$LOG"; export CACTUS_TELEMETRY=0
predict() {
  local pids=() i
  for ((i = 0; i < N; i++)); do
    $PY scripts/mirage_predict.py --arm "$ARM" --split "$1" --weights "$CACT" --threads 1 --shard $i/$N "${@:2}" > "$LOG/$ARM.$1.$i.log" 2>&1 & pids+=($!)
    [ $i = 0 ] && sleep 5
  done
  for p in "${pids[@]}"; do wait "$p" || { echo "a $1 process failed, see $LOG/$ARM.$1.*.log" >&2; exit 1; }; done
}
predict val "$@"; $PY scripts/evaluate.py --arm "$ARM" --split val --select-presence
predict test "$@"; predict test_full "$@"; $PY scripts/evaluate.py --arm "$ARM" --split test
