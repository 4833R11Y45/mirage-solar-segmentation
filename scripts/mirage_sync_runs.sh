#!/bin/bash
# mirage_sync_runs.sh <run> [<run> ...]
# Copies the newest checkpoint of each Modal training run to $SOLAR_WORK/mirage/modal_sync/<run>, every 10 minutes (EVERY=seconds),
# until all are finished. Prints nothing unless a download fails or a run is finished.
# To continue a run whose volume folder is gone: modal volume put solar-baselines <copy> mirage/runs/<run>, then launch it again.
: "${SOLAR_WORK:?set SOLAR_WORK to the work directory}"; PY=${PYTHON:-python}; OUT=$SOLAR_WORK/mirage/modal_sync; mkdir -p "$OUT"; todo=("$@")
while [ ${#todo[@]} -gt 0 ]; do
  left=()
  for r in "${todo[@]}"; do
    new=$($PY -m modal volume get solar-baselines "mirage/runs/$r/saved_step.txt" - 2>/dev/null | grep -m1 -oE '^(end|[0-9]+)')
    files=$($PY -m modal volume ls solar-baselines "mirage/runs/$r" 2>&1); done=; grep -q "modal.json" <<< "$files" && done=1
    if [ -n "$done" ] || { [ -n "$new" ] && [ "$new" != "$(cat "$OUT/$r/saved_step.txt" 2>/dev/null)" ]; }; then
      rm -rf "$OUT/.$r"; mkdir -p "$OUT/.$r"
      if $PY -m modal volume get --force solar-baselines "mirage/runs/$r" "$OUT/.$r/" > "$OUT/$r.log" 2>&1 && $PY - "$OUT/.$r/$r" <<'X'
import sys
from pathlib import Path
from safetensors import safe_open
for f in Path(sys.argv[1]).glob("*.safetensors"):
    with safe_open(str(f), "np") as s: assert len(list(s.keys()))
assert (Path(sys.argv[1]) / "params.safetensors").exists()
X
      then rm -rf "$OUT/$r.old"; [ -d "$OUT/$r" ] && mv "$OUT/$r" "$OUT/$r.old"; mv "$OUT/.$r/$r" "$OUT/$r"; rm -rf "$OUT/.$r" "$OUT/$r.old"
      else echo "$(date +%T) SYNC FAILED $r, see $OUT/$r.log"; done=; fi
    fi
    if [ -n "$done" ]; then echo "$(date +%T) $r is finished and copied"; else left+=("$r"); fi
  done
  todo=("${left[@]}"); [ ${#todo[@]} -gt 0 ] && sleep "${EVERY:-600}"
done
