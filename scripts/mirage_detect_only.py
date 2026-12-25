"""Can the shipped engine return every head detection, without the decoder choosing? Compares describe() options with the
JAX proposals on val tune tiles.   python scripts/mirage_detect_only.py <weights.cact> <run dir of its perception> [tiles]"""
import os, sys, time
from pathlib import Path
os.environ["CACTUS_TELEMETRY"] = "0"; os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jax, numpy as np
from cactus.agent import runtime
from solar.mirage.data import image, val_subsets
from solar.mirage.model import dense, encode, proposals
from solar.mirage.runs import load_run
runtime.set_threads(2)
import cactus
params, cfg = load_run(sys.argv[2]); engine = cactus.Mirage(weights=sys.argv[1]); n = int(sys.argv[3]) if len(sys.argv) > 3 else 20
forward = jax.jit(lambda x: proposals(cfg, dense(cfg, params["dense"], encode(cfg, params, x))))
rows = list(val_subsets()[1].sample(n, random_state=2).itertuples()); tiles = [image(r) for r in rows]; truth = [[np.asarray(a[0]) for a in forward(t[None])] for t in tiles]
options = {"default": {}, "objects": {"sections": ["objects"]}, "objects bbox,score,mask": {"sections": ["objects"], "fields": ["bbox", "score", "mask"]},
           "objects name,bbox,score,mask": {"sections": ["objects"], "fields": ["name", "bbox", "score", "mask"]}, "bbox,score,mask, no sections": {"fields": ["bbox", "score", "mask"]},
           "objects, no fields": {"sections": ["objects"], "fields": []}, "no sections": {"sections": []}, "max_tokens 0": {"max_tokens": 0}}
for name, o in options.items():
    ms, got, want, matched, err = [], 0, 0, 0, None
    for t, (b, s) in zip(tiles, truth):
        began = time.perf_counter()
        try: r = engine.describe(t, mask_format="bitmap", **o)
        except Exception as e: err = str(e)[:120]; break
        ms.append(time.perf_counter() - began); found = {tuple(x["bbox"]) for x in r.get("objects") or [] if x.get("bbox")}; keep = b[s >= .3]
        got += len(found); want += len(keep); matched += sum(any(np.abs(np.array(f) - k).max() <= 1 for f in found) for k in keep)
    print(f"{name:32} {err or f'engine boxes {got}, JAX proposals {want}, matched {matched}, median {np.median(ms) * 1e3:.0f} ms'}", flush=True)
