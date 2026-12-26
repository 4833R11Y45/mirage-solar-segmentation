#!/usr/bin/env bash
# Whole baseline chain on a tiny subset: train, predict, evaluate, export, quantize, predict, evaluate, benchmarks.
# Everything goes to $ROOT (default: smoke/ in the work folder). The scores are meaningless; the point is that every stage runs.
#   smoke_baselines.sh <segformer|yolo> [cpu|cuda]
set -euo pipefail
KIND=$1; DEV=${2:-cpu}
PY=${PY:-python}  # of the solar_baselines environment
VAL=${VAL:-100}
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
ROOT=${ROOT:-$($PY -c "from solar.eval.select import WORK; print(WORK)")/smoke}
mkdir -p "$ROOT/weights"
if [ "$KIND" = segformer ]; then
  ARM=segformer_b0_ft; RUN=$ROOT/runs/segformer_b0; BEST=$RUN/best.pt
  rm -rf "$RUN"
  $PY scripts/train_segformer.py --out "$RUN" --epochs 4 --batch 4 --workers 2 --device "$DEV" --limit-train 300 --limit-val "$VAL"
else
  ARM=yolo26n_seg_ft; RUN=$ROOT/runs/yolo26n_seg; BEST=$RUN/weights/best.pt
  rm -rf "$RUN"
  DEVICE=$([ "$DEV" = cuda ] && echo 0 || echo cpu)
  (cd "$ROOT/weights" && [ -f yolo26n-seg.pt ] || $PY -c "from ultralytics import YOLO; YOLO('yolo26n-seg.pt')")
  $PY scripts/train_yolo.py --out "$RUN" --layout "$ROOT/yolo_layout" --pretrained "$ROOT/weights/yolo26n-seg.pt" \
    --epochs 6 --batch 4 --workers 2 --device "$DEVICE" --limit-train 300 --limit-val "$VAL"
fi
score() { $PY scripts/evaluate.py --arm "$1" --split val --limit "$VAL" --root "$ROOT" --select-presence > /dev/null; }
$PY scripts/predict_torch.py --arm $ARM --kind "$KIND" --weights "$BEST" --split val --limit "$VAL" --root "$ROOT"
score $ARM
$PY scripts/export_onnx.py --kind "$KIND" --weights "$BEST" --out "$ROOT/weights/${ARM}_fp32.onnx"
$PY scripts/quantize_onnx.py --kind "$KIND" --fp32 "$ROOT/weights/${ARM}_fp32.onnx" --out "$ROOT/weights/${ARM}_int8.onnx" --calibration 32 --val "$VAL"
for q in fp32 int8; do
  $PY scripts/predict_onnx.py --arm ${ARM}_onnx_$q --kind "$KIND" --weights "$ROOT/weights/${ARM}_$q.onnx" --split val --limit "$VAL" --root "$ROOT"
  score ${ARM}_onnx_$q
done
echo SMOKE_DONE "$KIND"
