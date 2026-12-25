#!/usr/bin/env bash
# Everything after training for one baseline: ONNX export, int8, predictions with both, PyTorch predictions, scores.
#   finish_baseline.sh <segformer|yolo> [weights.pt]
# Without weights.pt it takes the best checkpoint of runs/$RUN in the work folder. Environment:
#   RUN=name ARM=name     training run and arm to write (default: segformer_b0 -> segformer_b0_ft, yolo26n_seg -> yolo26n_seg_ft)
#   LABEL=text           shown in the comparison, for example "40 epochs, jitter 0.7"
#   FETCH=modal          first copy the run from the Modal volume (docs/modal.md)
#   ONNX_ON=local|modal  where ONNX inference runs (default local; docs/modal.md)
#   MODAL_SPLITS=val,test,test_full  splits to run there; the others run locally
#   DEV=cuda|cpu         device of the PyTorch predictions (default cuda)
#   PY=python            interpreter of the solar_baselines environment
#   LIMIT=n              quick test: only n images of val and test (written as a subset; use a new ARM name), no complete GeoTIFFs
#   SKIP="export quantize onnx_fp32 onnx_int8 torch"  finished stages to leave out in a rerun
# Each stage prints "STAGE ...". Modal commands are retried, so a short network failure does not end the chain.
set -euo pipefail
KIND=$1; PY=${PY:-python}; DEV=${DEV:-cuda}; ONNX_ON=${ONNX_ON:-local}; MODAL_SPLITS=${MODAL_SPLITS:-val,test,test_full}
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
WORK=$($PY -c "from solar.eval.select import WORK; print(WORK)")
LIMIT=${LIMIT:-}; SUB=${LIMIT:+--limit $LIMIT}; SPLITS="val test test_full"; SHOTS=""
if [ -n "$LIMIT" ]; then
  SPLITS="val test"; SHOTS="--val $LIMIT --calibration $((LIMIT < 128 ? LIMIT : 128))"
  [ "$ONNX_ON" = local ] || { echo "LIMIT works with ONNX_ON=local only" >&2; exit 2; }
fi
case $KIND in
  segformer) ARM=${ARM:-segformer_b0_ft}; RUN=${RUN:-segformer_b0}; FILE=best.pt ;;
  yolo) ARM=${ARM:-yolo26n_seg_ft}; RUN=${RUN:-yolo26n_seg}; FILE=weights/best.pt ;;
  *) echo "unknown model $KIND" >&2; exit 2 ;;
esac
stage() { echo "STAGE $ARM $* $(date +%T)"; }
todo() { [[ " ${SKIP:-} " != *" $1 "* ]]; }
retry() {
  for i in 1 2 3 4 5 6; do
    if "$@"; then return 0; fi
    stage "retry $i in $((i * 60)) s"; sleep $((i * 60))
  done
  return 1
}
trap 'echo "STAGE $ARM FAILED in line $LINENO"' ERR
BEST=${2:-$WORK/runs/$RUN/$FILE}
if [ "${FETCH:-}" = modal ]; then
  stage download
  mkdir -p "$WORK/runs"
  retry $PY -m modal volume get --force solar-baselines "runs/$RUN" "$WORK/runs/"
fi
FP32=$WORK/weights/${ARM}_fp32.onnx; INT8=$WORK/weights/${ARM}_int8.onnx
score() {
  $PY scripts/evaluate.py --arm "$1" --split val --select-presence $SUB > /dev/null
  $PY scripts/evaluate.py --arm "$1" --split test $SUB > /dev/null
  if [ -n "$LIMIT" ]; then stage "published protocols left out (LIMIT)"; else
    $PY scripts/evaluate_published.py --arm "$1" | { grep SKIPPED || true; }  # an error is printed and stops the chain
  fi
  if [ -n "${LABEL:-}" ]; then $PY -c "import sys; from solar.eval.contract import update_arm; update_arm(sys.argv[1], label=sys.argv[2])" "$1" "$LABEL"; fi
}
if todo export; then
stage export
$PY scripts/export_onnx.py --kind "$KIND" --weights "$BEST" --out "$FP32"
fi
if todo quantize; then
stage quantize
$PY scripts/quantize_onnx.py --kind "$KIND" --fp32 "$FP32" --out "$INT8" $SHOTS
fi
for q in fp32 int8; do
  todo onnx_$q || continue
  stage onnx_$q
  FILE=$WORK/weights/${ARM}_$q.onnx
  if [ "$ONNX_ON" = modal ]; then
    retry $PY -m modal run modal_predict.py --arm ${ARM}_onnx_$q --kind "$KIND" --weights "$FILE" --splits "$MODAL_SPLITS"
  fi
  for s in $SPLITS; do
    if [ "$ONNX_ON" = modal ] && [[ ",$MODAL_SPLITS," = *",$s,"* ]]; then continue; fi
    $PY scripts/predict_onnx.py --arm ${ARM}_onnx_$q --kind "$KIND" --weights "$FILE" --split $s $SUB
  done
  if [ "$ONNX_ON" = modal ] && [[ ",$MODAL_SPLITS," = *",test,"* ]]; then
    retry $PY -m modal run modal_predict.py --arm ${ARM}_onnx_$q --kind "$KIND" --weights "$FILE" --splits test --shift
  else
    $PY scripts/predict_onnx.py --arm ${ARM}_onnx_$q --kind "$KIND" --weights "$FILE" --split test --shift $SUB
  fi
  $PY scripts/evaluate_shift.py --arm ${ARM}_onnx_$q --split test $SUB
  score ${ARM}_onnx_$q
done
if todo torch; then
stage torch_predictions
for s in $SPLITS; do
  $PY scripts/predict_torch.py --arm $ARM --kind "$KIND" --weights "$BEST" --split $s --device "$DEV" $SUB
done
score $ARM
[ -n "$LIMIT" ] || { stage diagnose_shift
$PY scripts/diagnose_shift.py --arm $ARM; }
fi
stage DONE
