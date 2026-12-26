#!/bin/bash
# mirage_pilot_engine.sh <name> <weights.cact> <report|tune> <processes> [mirage_predict.py args]
# Engine predictions and scores on a fixed val subset. Needs SOLAR_WORK; PYTHON selects the interpreter (default: python).
set -uo pipefail
cd "$(dirname "$0")/.."; : "${SOLAR_WORK:?set SOLAR_WORK to the work directory}"
NAME=$1 CACT=$2 SUB=$3 N=$4; shift 4; W=$SOLAR_WORK/mirage; PY=${PYTHON:-python}; mkdir -p "$W/logs" "$W/pilot_preds"
for ((i = 0; i < N; i++)); do
  $PY scripts/mirage_predict.py --arm "$NAME" --split val --subset "$SUB" --weights "$CACT" --threads 1 --shard $i/$N --out "$W/pilot_preds" "$@" > "$W/logs/$NAME.$SUB.$i.log" 2>&1 &
  [ $i = 0 ] && sleep 5
done; wait
SHIFT=""; case " $* " in *" --shift "*) SHIFT=--shift;; esac
$PY scripts/mirage_score_engine.py "$NAME" "$SUB" $SHIFT --from "$W/pilot_preds" | tee "$W/pilot_preds/$NAME.$SUB${SHIFT:+.shift}.txt"
