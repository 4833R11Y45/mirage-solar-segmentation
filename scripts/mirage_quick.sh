#!/bin/bash
# mirage_quick.sh [tiles]
# The whole Mirage chain on a small dataset, about half an hour on a laptop: published weights, detector training, export check, decoder LoRA,
# engine prediction, cut-off on val, scoring. It checks that every step works on your machine; the scores mean nothing.
#
#   export SOLAR_WORK=<new empty folder>
#   python scripts/build_solar512.py --sample --out "$SOLAR_WORK/solar512"
#   bash scripts/mirage_quick.sh
#
# tiles (default 48): val and test tiles to predict. PYTHON selects the interpreter (default: python), N the prediction processes.
set -euo pipefail
cd "$(dirname "$0")/.."; : "${SOLAR_WORK:?set SOLAR_WORK to a new folder for the try-out}"
TILES=${1:-48}; N=${N:-4}; PY=${PYTHON:-python}; export CACTUS_TELEMETRY=0
RUN=$SOLAR_WORK/mirage/runs/quick; LORA=$SOLAR_WORK/mirage/lora; P=$SOLAR_WORK/preds; W=$LORA/quick/mirage.cact
if [ -e "$RUN" ] || [ -e "$P/quick" ] || [ -e "$P/quick_raw" ]; then echo "there is an earlier try-out in $SOLAR_WORK (runs/quick, preds/quick*); remove it or use another folder" >&2; exit 1; fi
step() { echo "== $* ($((SECONDS / 60)) min)"; }
predict() {  # arm split min-score
  local pids=() i
  for ((i = 0; i < N; i++)); do
    $PY scripts/mirage_predict.py --arm "$1" --split "$2" --weights "$W" --rule all --min-score "$3" --threads 1 --limit "$TILES" --shard $i/$N & pids+=($!)
    [ $i = 0 ] && sleep 5
  done
  for i in "${pids[@]}"; do wait "$i"; done
}

step published weights; $PY scripts/mirage_fetch.py
step detector, mask head and encoder: 400 steps
$PY scripts/mirage_train_dense.py --name quick --rows 0 --steps 400 --batch 4 --lr 1e-3 --scope encoder --encoder-delay 100 --encoder-lr 3e-5 --jitter 0.7
step engine against training model; $PY scripts/mirage_check_export.py "$RUN" 10
step decoder LoRA
$PY scripts/mirage_make_jsonl.py --out "$LORA/quick_data" --train-per-source 32 --validation 16
$PY scripts/mirage_lora.py --name quick --name-all --epochs 1 --data "$LORA/quick_data" --perception "$RUN"
step predict "$TILES" val tiles and choose the cut-off; predict quick_raw val 0
$PY scripts/mirage_cutoff.py sweep "$P/quick_raw" --limit "$TILES" | tee "$P/quick_raw/sweep.txt"
CUT=$(sed -n 's/^quick_raw: cut-off \([0-9.]*\) .*/\1/p' "$P/quick_raw/sweep.txt")
$PY scripts/mirage_cutoff.py apply "$P/quick_raw" "$P/quick" "$CUT" val
step predict and score "$TILES" test tiles at "$CUT"
predict quick val "$CUT"  # nothing left to predict: writes arm.json
predict quick test "$CUT"
$PY scripts/mirage_cutoff.py record "$P/quick" val test --limit "$TILES"
$PY scripts/evaluate.py --arm quick --split val --select-presence --limit "$TILES" > /dev/null
$PY scripts/evaluate.py --arm quick --split test --limit "$TILES"
step "done: $SOLAR_WORK/results/quick__test.json"
