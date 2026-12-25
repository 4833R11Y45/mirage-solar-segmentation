"""Rank candidates on the frozen 600-tile val subset with a paired bootstrap (tiles resampled within each source).

  python scripts/mirage_compare.py engine:lora_a engine:lora_b head:run_a:0.4

engine:<name>       PNGs in $SOLAR_WORK/mirage/pilot_preds/<name>/val, i.e. what a deployed .cact returns
head:<run>:<score>  every head proposal above the score, computed in JAX: an upper bound, NOT deployed
Prints pooled IoU and mean IoU per positive tile, plain and shifted off-centre (head only), then every pairwise difference
with its 95% interval. An interval containing zero is a tie."""
import itertools, os, sys
from pathlib import Path
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from solar.mirage.data import SOURCES, WORK, mask, val_subsets
from solar.eval.shift import OFFSET
rows = val_subsets()[0]; tiles = list(rows.itertuples()); source, positive = rows.source.to_numpy(), rows.has_panel.to_numpy()
truth = [mask(r) for r in tiles]; counts, moved = {}, {}
for item in sys.argv[1:]:
    kind, name, *score = item.split(":")
    if kind == "engine":
        folder = WORK / "pilot_preds" / name / "val"; preds = [np.asarray(Image.open(folder / f"{r.sample_id}.png")) > 0 for r in tiles]
        counts[item] = np.array([((p & g).sum(), (p | g).sum()) for p, g in zip(preds, truth)], float)
    else:
        from solar.mirage.evaluate import THRESHOLDS, run
        from solar.mirage.runs import load_run
        params, cfg = load_run(WORK / "runs" / name); k = int(np.argmin(np.abs(THRESHOLDS - float(score[0]))))
        table = lambda rec: np.array([(r["inter"][k], r["pred"][k] + r["gt"] - r["inter"][k]) for r in rec], float)
        counts[item], moved[item] = table(run(cfg, params, rows)), table(run(cfg, params, rows, shift=OFFSET))
rng = np.random.default_rng(0); draws = [np.concatenate([rng.choice(np.flatnonzero(source == s), (source == s).sum()) for s in SOURCES]) for _ in range(2000)]
pooled = lambda a, i: a[i, 0].sum() / max(a[i, 1].sum(), 1)
def per_tile(a, i):
    i = i[positive[i]]; return (a[i, 0] / np.maximum(a[i, 1], 1)).mean()
everything = np.arange(len(tiles))
for name, a in counts.items():
    print(f"{name:34} pooled {pooled(a, everything):.3f}  per positive tile {per_tile(a, everything):.3f}  " + "  ".join(f"{s} {pooled(a, np.flatnonzero(source == s)):.3f}" for s in SOURCES)
          + (f"  | shifted: pooled {pooled(moved[name], everything):.3f} per tile {per_tile(moved[name], everything):.3f}" if name in moved else ""))
for x, y in itertools.combinations(counts, 2):
    text = []
    for label, table in (("plain", counts), ("shifted", moved)):
        if x in table and y in table:
            for metric, f in (("pooled", pooled), ("per tile", per_tile)):
                lo, hi = np.quantile([f(table[x], i) - f(table[y], i) for i in draws], [.025, .975]); text.append(f"{label} {metric} [{lo:+.3f}, {hi:+.3f}]{' tie' if lo <= 0 <= hi else ''}")
    print(f"{x} - {y}: " + ", ".join(text))
