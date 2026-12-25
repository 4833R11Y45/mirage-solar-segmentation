"""Score saved engine predictions on a fixed val subset: python scripts/mirage_score_engine.py <arm> report|tune [--from <preds root>]

Pixel IoU/F1 from the PNGs, box recall (IoU>=0.5) of the selected objects, box recall is not computed with --shift; and the text fields (presence, count)."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd
from PIL import Image
from solar.eval.shift import shifted, split_name
from solar.mirage import labels
from solar.mirage.data import PROJECT_WORK, SOURCES, instances, mask, val_subsets
from solar.mirage.evaluate import box_iou
p = argparse.ArgumentParser(); p.add_argument("arm"); p.add_argument("subset", choices=["report", "tune"]); p.add_argument("--from", dest="root", default=str(PROJECT_WORK / "preds"))
p.add_argument("--shift", action="store_true", help="score the off-centre predictions (BDAPPV rows)")
a = p.parse_args(); folder = Path(a.root) / a.arm / (split_name("val") if a.shift else "val"); inst = instances(); out = []
meta = {r["sample_id"]: r for r in map(json.loads, open(folder / "meta.jsonl"))}
rows = val_subsets()[a.subset == "tune"]; rows = rows[rows.source != "bradbury"] if a.shift else rows; missing = [s for s in rows.sample_id if s not in meta]
if missing: print(f"WARNING: {len(missing)} of {len(rows)} rows have no prediction and are left out")
for r in rows[~rows.sample_id.isin(missing)].itertuples():
    pred = np.asarray(Image.open(folder / f"{r.sample_id}.png")) > 0; gt = (shifted(mask(r)) if a.shift else mask(r)).copy(); m = meta[r.sample_id]
    for x in (pred := pred.copy(), gt): x[int(r.valid_h):] = False; x[:, int(r.valid_w):] = False
    true = inst.get(r.sample_id); boxes = np.array([o["bbox"] for o in m["instances"]], float).reshape(-1, 4); n = 0 if true is None else len(true); hits = 0
    if n and len(boxes) and not a.shift: hits = int((box_iou(true[["x0", "y0", "x1", "y1"]].to_numpy(float), boxes).max(1) >= .5).sum())
    scene = (m["extra"].get("scene") or {}); said = scene.get("solar panels"); d = {"source": r.source, "panel": r.has_panel, "i": (pred & gt).sum(), "p": pred.sum(), "g": gt.sum(), "n": n, "hits": hits, "boxes": len(boxes),
        "fired": pred.any(), "ms": m["latency_ms"], "present_ok": (said == "present") == r.has_panel if said in ("present", "none") else np.nan,
        "count_ok": scene.get("count") == labels.count_label(n) if r.has_panel and "count" in scene else np.nan}
    out.append(d)
t = pd.DataFrame(out); table = {}
for s in (*SOURCES, "all"):
    q = t if s == "all" else t[t.source == s]; i, pr, g = q.i.sum(), q.p.sum(), q.g.sum()
    table[s] = {"images": len(q), "box_recall": q.hits.sum() / max(q.n.sum(), 1), "pixel_IoU": i / max(pr + g - i, 1), "pixel_F1": 2 * i / max(pr + g, 1), "precision": i / max(pr, 1), "recall": i / max(g, 1),
                "neg_fired": q[~q.panel].fired.mean(), "pos_found": q[q.panel].fired.mean(), "boxes": q.boxes.mean(), "text_presence_acc": pd.to_numeric(q.present_ok).mean(), "text_count_acc_pos": pd.to_numeric(q.count_ok).mean(), "ms_median": q.ms.median()}
print(pd.DataFrame(table).T.astype(float).round(3).to_string())
