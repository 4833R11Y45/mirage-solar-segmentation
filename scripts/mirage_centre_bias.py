"""Do the scores depend on BDAPPV panels sitting in the tile centre? Val report rows only.

  python scripts/mirage_centre_bias.py <run dir> <threshold>
Shifts image and mask together by (96, 96) px with reflected borders, and scores a fixed central box as a blind baseline
(box = median train box per source, drawn on every tile)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from solar.mirage import evaluate
from solar.mirage.data import SOURCES, eval_rows, instances, mask, val_subsets
from solar.mirage.runs import load_run
rows = val_subsets()[0]; inst = instances(); train = eval_rows("train"); positive = set(train[train.has_panel].sample_id); src = train.set_index("sample_id").source
params, cfg = load_run(sys.argv[1]); t = int(np.argmin(np.abs(evaluate.THRESHOLDS - float(sys.argv[2]))))
plain = evaluate.run(cfg, params, rows); moved = evaluate.run(cfg, params, rows, shift=96)
for s in SOURCES:
    f = lambda rec, pos: [r for r in rec if r["source"] == s and (r["has_panel"] or not pos)]
    b = np.concatenate([v[["x0", "y0", "x1", "y1"]].to_numpy(float) for k, v in inst.items() if k in positive and src[k] == s]); x0, y0, x1, y1 = np.median(b, 0).astype(int)
    blind = np.zeros((512, 512), bool); blind[y0:y1, x0:x1] = True; g = [mask(r) for r in rows[rows.source == s].itertuples()]; p = [m for m in g if m.any()]
    pooled = lambda ms: sum((blind & m).sum() for m in ms) / sum((blind | m).sum() for m in ms)
    found = lambda rec: np.mean([r["inter"][t] > 0 for r in f(rec, True)])
    print(s, "| IoU original %.3f shifted %.3f" % (evaluate._iou(f(plain, False))[t], evaluate._iou(f(moved, False))[t]), "| positive tiles with a hit %.2f -> %.2f" % (found(plain), found(moved)),
          "| blind box: IoU all tiles %.3f, positives only %.3f, positives hit %.2f" % (pooled(g), pooled(p), np.mean([(blind & m).any() for m in p])), flush=True)
