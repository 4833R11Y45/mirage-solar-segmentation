"""Losses that turn Mirage's class-agnostic dense head into a solar-panel detector/segmenter.

Panels are the only positives; every other object, and the text channel, is background. General abilities are given up
on purpose. The published training losses are unknown, so the standard loss for each output type is used.
"""
import jax
import jax.numpy as jnp
from cactus.model.mirage import SCALE

from .model import GRID, bilinear, mask_probs, support

UP256 = bilinear(256)
CELL = SCALE / GRID


def _take(a, cells):
    return jnp.take_along_axis(a.reshape(len(a), GRID * GRID, -1), cells[..., None], 1)


def giou(a, b):
    lo, hi = jnp.maximum(a[..., :2], b[..., :2]), jnp.minimum(a[..., 2:], b[..., 2:])
    inter = jnp.prod(jnp.clip(hi - lo, 0), -1)
    area = lambda z: jnp.prod(jnp.clip(z[..., 2:] - z[..., :2], 0), -1)
    union = area(a) + area(b) - inter + 1e-6
    hull = jnp.prod(jnp.maximum(a[..., 2:], b[..., 2:]) - jnp.minimum(a[..., :2], b[..., :2]), -1) + 1e-6
    return inter / union - (hull - union) / hull


def losses(out, boxes, used, picked, masks, weights, small_power=0.0):
    """boxes [b,n,4] on 0..1000 axes, used [b,n] 0/1; picked [b,m] indices of the instances whose masks [b,m,256,256] are given."""
    g = boxes / CELL
    side = jnp.maximum(g[..., 2:] - g[..., :2], 1e-3)
    # Optional emphasis on small panels: weight 1 at a 32 px short side, growing as (32/side)^power, capped at 3.
    short = side.min(-1) * 8
    w = used * jnp.clip((32 / jnp.maximum(short, 1)) ** small_power, 1.0, 3.0)
    n = jnp.maximum(w.sum(), 1.0)
    middle = (g[..., :2] + g[..., 2:]) / 2
    base = jnp.floor(middle).clip(0, GRID - 1)

    # Heat: CenterNet focal loss. Sigma has a floor of half a cell, because a 12 px panel is only 1.5 cells wide.
    sigma = jnp.maximum(side / 6, 0.5)
    c = jnp.arange(GRID)
    gx = jnp.exp(-((c - base[..., 0:1]) ** 2) / (2 * sigma[..., 0:1] ** 2))
    gy = jnp.exp(-((c - base[..., 1:2]) ** 2) / (2 * sigma[..., 1:2] ** 2))
    peak = (gy[..., :, None] * gx[..., None, :] * used[..., None, None]).max(1)
    z = out["heat"][..., 0].astype(jnp.float32)
    q = jax.nn.sigmoid(z)
    cells = (base[..., 1] * GRID + base[..., 0]).astype(int)
    zc = _take(z[..., None], cells)[..., 0]
    l_pos = -(w * (1 - jax.nn.sigmoid(zc)) ** 2 * jax.nn.log_sigmoid(zc)).sum() / n
    l_neg = -((1 - peak) ** 4 * q ** 2 * jax.nn.log_sigmoid(-z)).sum() / n
    zt = out["heat"][..., 1].astype(jnp.float32)
    l_text = -(jax.nn.sigmoid(zt) ** 2 * jax.nn.log_sigmoid(-zt)).sum() / len(zt)

    # Box: GIoU is scale-free (12 px and 300 px panels share a batch); L1 fixes the centre. Neighbour cells inside the
    # panel learn the box too, so a peak one cell off still decodes well.
    l_box = 0.0
    for dx, dy, k in ((0, 0, 1.0), (1, 0, .25), (-1, 0, .25), (0, 1, .25), (0, -1, .25)):
        cx, cy = base[..., 0] + dx, base[..., 1] + dy
        ok = w * k * (cx >= 0) * (cy >= 0) * (cx < GRID) * (cy < GRID)
        if dx or dy:
            ok = ok * (cx + .5 >= g[..., 0]) * (cx + .5 <= g[..., 2]) * (cy + .5 >= g[..., 1]) * (cy + .5 <= g[..., 3])
        at = (cy.clip(0, 63) * GRID + cx.clip(0, 63)).astype(int)
        size, off = jnp.abs(_take(out["size"], at)[..., :2]), _take(out["offset"], at)[..., :2]
        mid = jnp.stack([cx, cy], -1) + off
        found = jnp.concatenate([mid - size / 2, mid + size / 2], -1)
        l1 = (jnp.abs(mid - middle) + jnp.abs(size - side)).sum(-1) / jnp.sqrt(side.min(-1).clip(1))
        l_box = l_box + (ok * (2 * (1 - giou(found, g)) + .25 * l1)).sum() / n

    # Mask: BCE + dice on the box-supported, bilinearly upsampled probability map, which is what the engine thresholds.
    mb = jnp.take_along_axis(boxes, picked[..., None], 1)
    mw = jnp.take_along_axis(w, picked, 1)
    up = lambda m: jnp.einsum("ai,bnij,cj->bnac", UP256, m, UP256)
    s = support(mb).astype(jnp.float32)
    pm = jnp.clip(up(mask_probs(out, mb) * s), 1e-4, 1 - 1e-4)
    area = (up(s) > .01).astype(jnp.float32)
    bce = -(masks * jnp.log(pm) + (1 - masks) * jnp.log(1 - pm))
    inter, total = (pm * masks * area).sum((-1, -2)), ((pm + masks) * area).sum((-1, -2))
    per = (bce * area).sum((-1, -2)) / area.sum((-1, -2)) + 1 - (2 * inter + 1) / (total + 1)
    l_mask = (mw * per).sum() / jnp.maximum(mw.sum(), 1.0)
    parts = {"pos": l_pos, "neg": l_neg, "text": l_text, "box": l_box, "mask": l_mask}
    return sum(weights[k] * v for k, v in parts.items()), parts


WEIGHTS = {"pos": 1.0, "neg": 1.0, "text": 0.1, "box": 1.0, "mask": 2.0}
