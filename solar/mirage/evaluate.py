"""Fast JAX scoring of dense-head parameters on solar512 rows (engine-equivalent proposals and masks)."""
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd

from ..eval.shift import shifted
from .data import image, instances, mask
from .model import dense, encode, full_masks, proposals

THRESHOLDS = np.round(np.concatenate([np.arange(.05, .3, .05), np.arange(.3, .95, .05)]), 2)


@partial(jax.jit, static_argnums=0)
def _score(cfg, params, pixels, gt, valid):
    out = dense(cfg, params["dense"], encode(cfg, params, pixels))
    boxes, scores = proposals(cfg, out)

    def one(o, b, s, g, v):
        m = full_masks({k: x[None] for k, x in o.items()}, b[None])[0] & v
        best = jnp.max(m * s[:, None, None], 0)
        t = jnp.asarray(THRESHOLDS, jnp.float32)
        inter = jax.vmap(lambda x: ((best >= x) & g).sum())(t)
        pred = jax.vmap(lambda x: (best >= x).sum())(t)
        # greedy oracle: best union of proposals above 0.3, chosen with the ground truth
        def step(state, _):
            cur, value = state
            i = ((cur | m) & g).sum((1, 2)); u = ((cur | m) | g).sum((1, 2))
            iou = jnp.where(s >= .3, i / jnp.maximum(u, 1), -1.0); k = jnp.argmax(iou)
            better = iou[k] > value
            return (jnp.where(better, cur | m[k], cur), jnp.maximum(value, iou[k])), None
        (cur, _), _ = jax.lax.scan(step, (jnp.zeros_like(g), 0.0), None, 24)
        return inter, pred, g.sum(), (cur & g).sum(), (cur | g).sum()
    res = jax.lax.map(lambda a: one(*a), ({k: out[k] for k in ("coef", "protos")}, boxes, scores, gt, valid))
    return boxes, scores, res


def run(cfg, params, rows, batch=4, shift=0):
    """One record per row: pixel counts per threshold, oracle counts, proposals. shift moves image and mask together
    (box recall is only meaningful with shift=0)."""
    out, rows = [], list(rows.itertuples())
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        pad = part + [part[-1]] * (batch - len(part))
        gt = np.stack([shifted(mask(r), shift) for r in pad]); valid = np.zeros_like(gt)
        for v, r in zip(valid, pad): v[:int(r.valid_h), :int(r.valid_w)] = True
        boxes, scores, res = jax.device_get(_score(cfg, params, np.stack([shifted(image(r), shift) for r in pad]), gt & valid, valid))
        for k, r in enumerate(part):
            out.append({"sample_id": r.sample_id, "source": r.source, "has_panel": r.has_panel, "inter": res[0][k], "pred": res[1][k],
                        "gt": int(res[2][k]), "oi": int(res[3][k]), "ou": int(res[4][k]), "boxes": boxes[k], "scores": scores[k]})
    return out


def box_iou(a, b):
    lo, hi = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(hi - lo, 0, None), -1)
    area = lambda z: np.prod(z[:, 2:] - z[:, :2], -1)
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def pick_threshold(records):
    """Threshold with the best mean over sources of the pooled pixel IoU."""
    value = np.mean([_iou(r) for _, r in _sources(records)], 0)
    return float(THRESHOLDS[int(np.argmax(value))])


def _sources(records):
    return [(s, [r for r in records if r["source"] == s]) for s in sorted({r["source"] for r in records})]


def _iou(records):
    i, p, g = (np.sum([r[k] for r in records], 0) for k in ("inter", "pred", "gt"))
    return i / np.maximum(p + g - i, 1)


def summary(records, threshold, cutoff=.3):
    t = int(np.argmin(np.abs(THRESHOLDS - threshold))); inst = instances(); table = {}
    groups = _sources(records) + [("all", records)]
    for name, rec in groups:
        i, p, g = (sum(r[k][t] if k != "gt" else r[k] for r in rec) for k in ("inter", "pred", "gt"))
        hit = {.3: [], threshold: []}; sides, extra = [], []
        for r in rec:
            for th in hit:
                keep = r["boxes"][r["scores"] >= th]
                if r["sample_id"] in inst:
                    b = inst[r["sample_id"]][["x0", "y0", "x1", "y1"]].to_numpy(float) / .512
                    m = box_iou(b, keep) if len(keep) else np.zeros((len(b), 1))
                    hit[th] += list(m.max(1) >= .5)
                    if th == threshold:
                        sides += list(np.minimum(b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]) * .512); extra.append((m.max(0) >= .5).sum() / max(1, len(keep)) if len(keep) else np.nan)
        small = np.array(sides) < 16 if sides else np.zeros(0, bool); h = np.array(hit[threshold])
        neg = [r for r in rec if not r["has_panel"]]
        table[name] = {"images": len(rec), "instances": len(h), "recall@0.3": np.mean(hit[.3]), "recall@t": h.mean(), "recall@t<16px": h[small].mean() if small.any() else np.nan,
                       "pixel_IoU": i / max(p + g - i, 1), "pixel_F1": 2 * i / max(p + g, 1), "precision": i / max(p, 1), "recall": i / max(g, 1),
                       "oracle_IoU": sum(r["oi"] for r in rec) / max(1, sum(r["ou"] for r in rec)),
                       "neg_images_fired": np.mean([r["pred"][t] > 0 for r in neg]) if neg else np.nan, "props>=t": np.mean([(r["scores"] >= threshold).sum() for r in rec])}
    return pd.DataFrame(table).T.astype(float).round(3)
