#!/usr/bin/env bash
# SegFormer-B0 and YOLO26n-seg trained on 100, 500 and 2,500 images: train, export, predict, score.
#   scripts/make_fewlabel_splits.py first; then: run_fewlabel.sh [arm ...]     arms: segformer_b0_n100 ... yolo26n_seg_n2500; default: all six
# The number of training steps is the same for every size: the images are repeated (with new augmentation) to 10,000 per epoch.
# SegFormer-B0: 10 epochs of batch 32 = 3,120 steps. YOLO26n-seg: 25 epochs of batch 64 = 3,925 steps. Epoch and threshold are chosen on val.
#   PY=python            interpreter of the solar_baselines environment
#   FETCH=modal          copy finished runs from the Modal volume instead of training here (docs/modal.md)
#   ONNX_ON=local|modal  where the predictions are made (default local)
set -euo pipefail
cd "$(dirname "$0")/.."; PY=${PY:-python}; export PYTHONDONTWRITEBYTECODE=1
WORK=$($PY -c "from solar.eval.select import WORK; print(WORK)"); DATA=$($PY -c "from solar.eval.select import DATASET; print(DATASET)")
[ $# -gt 0 ] || set -- segformer_b0_n{100,500,2500} yolo26n_seg_n{100,500,2500}
trap 'echo "STAGE $ARM FAILED in line $LINENO"' ERR
for ARM in "$@"; do
  stage() { echo "STAGE $ARM $* $(date +%T)"; }
  retry() { for i in 1 2 3 4; do "$@" && return 0; stage "retry $i"; sleep $((i * 60)); done; return 1; }
  N=${ARM##*_n}; IDS=$DATA/splits/fewlabel_$N.txt; RUN=$WORK/runs/$ARM; ONNX=$WORK/weights/${ARM}_fp32.onnx
  case $ARM in segformer_*) KIND=segformer; BEST=$RUN/best.pt ;; yolo*) KIND=yolo; BEST=$RUN/weights/best.pt ;; *) echo "unknown arm $ARM" >&2; exit 2 ;; esac
  if [ "${FETCH:-}" = modal ]; then
    stage download; retry $PY -m modal volume get --force solar-baselines "runs/$ARM" "$WORK/runs/"
  elif [ ! -f "$RUN/summary.json" ]; then
    stage train
    if [ $KIND = segformer ]; then
      $PY scripts/train_segformer.py --out "$RUN" --epochs 10 --batch 32 --jitter 0.7 --workers 8 --ids "$IDS" --epoch-images 10000
    else
      $PY scripts/train_yolo.py --out "$RUN" --layout "$WORK/yolo_layout_$N" --epochs 25 --batch 64 --jitter 0.7 --workers 8 --ids "$IDS" --epoch-images 10000
    fi
  fi
  [ -f "$RUN/summary.json" ] || { stage "NOT FINISHED"; exit 1; }
  stage export; $PY scripts/export_onnx.py --kind $KIND --weights "$BEST" --out "$ONNX"
  stage predict
  if [ "${ONNX_ON:-local}" = modal ]; then
    retry $PY -m modal run modal_predict.py --arm "$ARM" --kind $KIND --weights "$ONNX" --splits val,test,test_full
  else
    for s in val test test_full; do $PY scripts/predict_onnx.py --arm "$ARM" --kind $KIND --weights "$ONNX" --split $s; done
  fi
  stage score
  $PY scripts/evaluate.py --arm "$ARM" --split val --select-presence > /dev/null
  $PY scripts/evaluate.py --arm "$ARM" --split test > /dev/null
  $PY -c "import sys; from solar.eval.contract import update_arm; update_arm(sys.argv[1], label=sys.argv[2])" "$ARM" "$N training images, jitter 0.7, fp32"
  stage DONE
done
