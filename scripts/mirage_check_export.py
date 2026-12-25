"""Does the native engine reproduce the JAX forward after export? Held-out val (tune) tiles only.

  python scripts/mirage_check_export.py <run dir> [images]

Every object the engine's decoder references is matched to a JAX proposal; reports box, score and mask agreement, and how
many JAX proposals above 0.3 the decoder referenced (the engine only returns referenced detections)."""
import os, sys, json
from pathlib import Path
os.environ["CACTUS_TELEMETRY"] = "0"; os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jax, numpy as np
from functools import partial
from solar.mirage.data import image, val_subsets
from solar.mirage.decode import dedupe, rle_to_mask
from solar.mirage.model import dense, encode, full_masks, proposals
from solar.mirage.runs import load_run
from cactus.agent import runtime
run, limit = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 60
runtime.set_threads(1)
import cactus
params, cfg = load_run(run)


@jax.jit
def forward(rgb):
    out = dense(cfg, params["dense"], encode(cfg, params, rgb)); b, s = proposals(cfg, out)
    return b, s, full_masks(out, b)


engine = cactus.Mirage(weights=str(run / "mirage.cact"))
rows = val_subsets()[1]; rows = rows[rows.has_panel]; limit = min(limit, len(rows)); rows = rows.sample(limit, random_state=1)
box, score, iou, referenced, eligible, unmatched, area = [], [], [], 0, 0, 0, []
for r in rows.itertuples():
    rgb = image(r); b, s, m = (np.asarray(x[0]) for x in forward(rgb[None])); eligible += int((s >= .3).sum())
    for o in dedupe(engine.describe(rgb, mask_format="bitmap", keywords=["solar panel"]).get("objects") or []):
        if not o.get("mask"): continue
        d = np.abs(b - np.array(o["bbox"])).max(1) + 100 * np.abs(s - o["score"]); k = int(d.argmin())
        if np.abs(b[k] - o["bbox"]).max() > 5: unmatched += 1; continue
        e = rle_to_mask(o["mask"]); u = (e | m[k]).sum(); referenced += 1
        box.append(np.abs(b[k] - o["bbox"]).max()); score.append(abs(s[k] - o["score"])); iou.append((e & m[k]).sum() / u if u else 1.0); area.append(int(e.sum()))
out = {"images": limit, "engine_objects_matched": referenced, "engine_objects_unmatched": unmatched, "jax_proposals>=0.3": eligible,
       "box_diff_max_of_1000": {"median": float(np.median(box)), "max": float(np.max(box))}, "score_diff": {"median": float(np.median(score)), "max": float(np.max(score))},
       "mask_iou": {"median": float(np.median(iou)), "p10": float(np.quantile(iou, .1)), "min": float(np.min(iou))}, "empty_engine_masks": int(np.sum(np.array(area) == 0))} if box else {"error": "no objects", "unmatched": unmatched, "eligible": eligible}
(run / "export_check.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
