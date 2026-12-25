# Scoring

Every model ("arm") writes prediction files; the harness reads only those (`solar/eval/contract.py`).
Rows with `suspect_negative` or `no_imagery` are left out everywhere (`solar/eval/select.py`).

```bash
python scripts/evaluate.py --arm X --split val --select-presence   # sets the image-level area threshold in arm.json
python scripts/evaluate.py --arm X --split test                    # results/X__test.json, stitched GeoTIFFs
python scripts/compare.py --split test                             # table (CSV, Markdown) and paired differences
python scripts/bench_cpu.py --arm X                                # idle machine only; needs "predictor" in arm.json
python scripts/bench_browser.py --arm X_onnx_int8                  # headless Chromium, onnxruntime-web
```

`arm.json` keys read by the tools:

| key | used for |
|---|---|
| `file_bytes` | model size in the comparison (`size_bytes` is accepted too) |
| `parameters` | parameter count in the comparison |
| `label` | free text shown in the comparison, e.g. the training schedule |
| `predictor` | `{"factory": "module:function", "kwargs": {...}}`; needed by both benchmarks |
| `weights_sha256` | ties predictions and thresholds to the weights |
| `thresholds.score` | score threshold, if the arm has one chosen on val |
| `predictions` | per split `{"weights_sha256": ..., "score": ...}` used to make it; required if `thresholds.score` is set |
| `thresholds.presence_*` | written by `evaluate.py --select-presence`; do not edit |

`evaluate.py` stops when these do not match: val masks or val predictions changed after the presence area
was chosen, a threshold chosen on a subset is used for a full split, a prediction set was made with other
settings, or `test_full` is incomplete (`--no-stitched` leaves it out, and the comparison then says NOT
SCORED). `compare.py` refuses arms scored on different masks. `diagnose_shift.py --arm X` checks val
predictions for a systematic one-pixel offset.

`instance` metrics use the model's own instance map if it wrote one. `instance_cc` uses connected
components of the semantic mask for every arm, which is how the ground truth instances are defined.
Intervals come in two kinds: `images` resamples tiles, `origins` resamples installations and GeoTIFFs,
which is wider because tiles of one GeoTIFF are not independent.
