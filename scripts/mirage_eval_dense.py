"""Score stock or trained perception weights on the fixed val subsets in JAX: python scripts/mirage_eval_dense.py [run dir]"""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import numpy as np
from solar.mirage.data import WORK, val_subsets
from solar.mirage.evaluate import THRESHOLDS, _iou, _sources, pick_threshold, run, summary
from solar.mirage.runs import load_run
folder = sys.argv[1] if len(sys.argv) > 1 else None
params, cfg = load_run(folder); out = Path(folder) / "val_report_quantised.txt" if folder else WORK / "stock_val_report_jax.txt"
report, tune = val_subsets(); a, b = run(cfg, params, tune), run(cfg, params, report); t = pick_threshold(a)
text = f"threshold {t} (tune)\n{summary(b, t).to_string()}\nIoU by threshold on tune: " + str({s: dict(zip(THRESHOLDS.tolist(), np.round(_iou(r), 3).tolist())) for s, r in _sources(a)})
out.write_text(text); print(text)
