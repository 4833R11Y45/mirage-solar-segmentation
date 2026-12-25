"""Best IoU any mask on Mirage's 128x128 prototype grid can reach on solar512 ground truth (train+val rows; never test).
area: GT area-averaged to 128, bilinearly upsampled as the engine does, threshold 0.5.
fitted: the 128-grid logits are optimised per image against GT, an upper-bound estimate for a perfect mask head."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2, jax, jax.numpy as jnp, numpy as np, optax, pandas as pd
from solar.mirage.data import WORK, eval_rows, instances, mask

y = np.clip((np.arange(512) + .5) / 4 - .5, 0, 127); lo = np.minimum(y.astype(int), 126)
UP = np.zeros((512, 128), np.float32); UP[np.arange(512), lo] = 1 - (y - lo); UP[np.arange(512), lo + 1] += y - lo


@jax.jit
def fit(gt):
    g = gt.astype(jnp.float32); start = (g.reshape(-1, 128, 4, 128, 4).mean((2, 4)) - .5) * 8
    up = lambda z: jnp.einsum("ai,nij,bj->nab", UP, jax.nn.sigmoid(z), UP)
    def loss(z):
        logit = (up(z) - .5) * 12
        return optax.sigmoid_binary_cross_entropy(logit, g).mean((1, 2)).sum()
    opt = optax.adam(.2)
    def step(c, _):
        z, s = c; u, s = opt.update(jax.grad(loss)(z), s); return (z + u, s), None
    (z, _), _ = jax.lax.scan(step, (start, opt.init(start)), None, 300)
    return up(z) >= .5


rows = pd.concat([eval_rows("train"), eval_rows("val")]).query("has_panel")
rows = rows.groupby("source").sample(400, random_state=1)
inst = instances(); out, per = [], []
batch = list(rows.itertuples())
for i in range(0, len(batch), 16):
    part = batch[i:i + 16]; gts = np.stack([mask(r) for r in part]); fitted = np.asarray(fit(jnp.asarray(np.resize(gts, (16, 512, 512)))))
    for r, g, f in zip(part, gts, fitted):
        area = (UP @ cv2.resize(g.astype(np.float32), (128, 128), interpolation=cv2.INTER_AREA) @ UP.T) >= .5
        out.append({"source": r.source, **{f"{k}_{n}": v for n, q in (("area", area), ("fitted", f)) for k, v in (("i", int((q & g).sum())), ("u", int((q | g).sum())))}})
        for s in inst.get(r.sample_id, pd.DataFrame()).itertuples() if r.sample_id in inst else ():
            w = np.s_[s.y0:s.y1, s.x0:s.x1]; per.append({"side": min(s.x1 - s.x0, s.y1 - s.y0), **{n: (q[w] & g[w]).sum() / max(1, (q[w] | g[w]).sum()) for n, q in (("area", area), ("fitted", f))}})
d, per = pd.DataFrame(out), pd.DataFrame(per); report = {}
for s, k in [*d.groupby("source"), ("all", d)]:
    report[s] = {"images": len(k), **{f"{n}_{m}": round(float(v), 4) for n in ("area", "fitted") for m, v in (("pooled", k[f"i_{n}"].sum() / k[f"u_{n}"].sum()), ("per_image", (k[f"i_{n}"] / k[f"u_{n}"]).mean()))}}
per["bin"] = pd.cut(per.side, [0, 8, 12, 16, 32, 1000]).astype(str)
report["by_instance_short_side_px"] = {b: {"n": len(k), "area": round(k.area.mean(), 3), "fitted": round(k.fitted.mean(), 3)} for b, k in per.groupby("bin")}
json.dump(report, open(WORK / "mask_grid_ceiling.json", "w"), indent=1); print(json.dumps(report, indent=1))
