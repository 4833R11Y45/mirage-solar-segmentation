"""Mirage perception path in JAX: encoder, dense head, mask head, proposals. Same maths as the engine.

The mask head is not in cactus-compute's JAX code. It is rebuilt here from the published description
(cactuscompute.com/blog/instance-segmentation) and the weights shipped in mirage.safetensors; its bitmaps agree with
the native engine at median IoU 0.99 (scripts/mirage_check_export.py).
"""
import jax
import jax.numpy as jnp
import numpy as np
from cactus.model.architecture import ZCRMSNorm
from cactus.model.mirage import (DEPLOY_BITS, SCALE, DenseHead, Mirage, _conv, _depthwise, centre_cell, load_mirage, peaks,
                                 rope_2d, stage_mask)
from cactus.model.mirage_finetune import stored

CANVAS, GRID, MASK_GRID = 512, 64, 128


def load(path):
    """(params as the engine sees them: quantised matrices round-tripped, rest FP16; config)"""
    params, cfg = load_mirage(str(path))
    params = stored(jax.tree.map(lambda a: np.asarray(a, np.float32), params), DEPLOY_BITS)
    return jax.tree.map(jnp.asarray, params), cfg


def _encode(self, pixels, extent):
    """Mirage.ground up to the dense head (cactus/model/mirage.py:338-362)."""
    c = self.cfg
    x, stages = self.stem(pixels, extent)
    grid = x.shape[1]
    valid = stage_mask(extent, grid, c.patch).reshape(len(x), grid * grid)
    keep = valid[..., None].astype(x.dtype)
    x = x.reshape(len(x), grid * grid, c.dim) * keep
    for block in self.body:
        x = block(x, keep, grid)
    cos, sin = rope_2d(c.attn_qk_dim, grid, c.enc_rope)
    rope = (jnp.concatenate([cos, jnp.ones((c.registers, cos.shape[1]), cos.dtype)]),
            jnp.concatenate([sin, jnp.zeros((c.registers, sin.shape[1]), sin.dtype)]))
    x = jnp.concatenate([x, jnp.broadcast_to(self.registers.astype(x.dtype), (len(x), c.registers, c.dim))], 1)
    seen = jnp.concatenate([valid, jnp.ones((len(x), c.registers), bool)], 1)
    mask = jnp.broadcast_to(seen[:, None, None, :], (len(x), 1, seen.shape[1], seen.shape[1]))
    held = seen[..., None].astype(x.dtype)
    levels = [x]
    for block in self.top:
        x = block(x, mask, held, rope)
        levels.append(x)
    cells = grid * grid
    enc = self.enc_norm(x[:, :cells])
    enc = enc + sum(norm(level[:, :cells]) * self.level_gates[i].astype(enc.dtype)
                    for i, (norm, level) in enumerate(zip(self.level_norms, levels[:-1])))
    return enc * held[:, :cells], stages


def _norm(p, x):
    return ZCRMSNorm(dtype=jnp.float32).apply({"params": p}, x)


def _lin(p, x):
    return x @ p["kernel"]


def encode(cfg, params, pixels):
    """512x512 uint8 tiles -> (enc, stages, stride-4 stem map)."""
    extent = jnp.full((len(pixels), 2), CANVAS, jnp.int32)
    enc, stages = Mirage(cfg).apply({"params": params}, pixels, extent, method=_encode)
    p = params["stem"]
    x = _norm(p["norm_0"], _conv(pixels.astype(jnp.float32) / 127.5 - 1.0, p["w0"], 2))
    s4 = jax.nn.silu(_norm(p["norm_1"], _lin(p["pw_1"], _depthwise(jax.nn.silu(x), p["dw_1"], 2))))
    return enc, stages, s4


def _branch(d, name, y, out):
    for i in range(2):
        h = _depthwise(jax.nn.silu(_norm(d[f"{name}_norm_{i}"], y)), d[f"{name}_dw_{i}"])
        y = y + _lin(d[f"{name}_pw_{i}"], h)
    return _lin(d[out], jax.nn.silu(_norm(d[f"{name}_final_norm"], y)))


def dense(cfg, d, features):
    """All head outputs: heat, size, offset [b,64,64,*], feat [b,64,64,128], protos [b,128,128,32], coef [b,64,64,32]."""
    enc, stages, s4 = features
    extent = jnp.full((len(enc), 2), CANVAS, jnp.int32)
    heat, size, offset, feat = DenseHead(cfg).apply({"params": d}, enc, stages, extent)
    up = jnp.repeat(jnp.repeat(feat, 2, 1), 2, 2) + _lin(d["edge"], s4)
    return {"heat": heat, "size": size, "offset": offset, "feat": feat,
            "protos": _branch(d, "proto", up, "protos"), "coef": _branch(d, "coef", feat, "coef")}


def support(boxes):
    """[..., 128, 128] cells whose centre is inside the box (0..1000 axes), plus the box-centre cell."""
    b = boxes * CANVAS / SCALE
    c = (jnp.arange(MASK_GRID) + .5) * 4
    inside = ((c >= b[..., 1:2]) & (c <= b[..., 3:4]))[..., :, None] & ((c >= b[..., 0:1]) & (c <= b[..., 2:3]))[..., None, :]
    cx, cy = (jnp.clip(((b[..., i] + b[..., i + 2]) / 8).astype(int), 0, 127) for i in (0, 1))
    return inside | ((jnp.arange(128)[:, None] == cy[..., None, None]) & (jnp.arange(128) == cx[..., None, None]))


def mask_probs(out, boxes):
    """[b,n,4] boxes on 0..1000 axes -> [b,n,128,128] probabilities before box support."""
    b, n = boxes.shape[:2]
    coef = jnp.take_along_axis(out["coef"].reshape(b, GRID * GRID, 32), centre_cell(boxes / SCALE, GRID)[..., None], 1)
    return jax.nn.sigmoid(jnp.einsum("bnr,bhwr->bnhw", coef, out["protos"]))


def bilinear(size):
    """[size, 128] matrix sampling the mask grid at output pixel centres, edge-clamped."""
    y = np.clip((np.arange(size) + .5) * MASK_GRID / size - .5, 0, MASK_GRID - 1)
    lo = np.minimum(y.astype(int), MASK_GRID - 2)
    w = np.zeros((size, MASK_GRID), np.float32)
    w[np.arange(size), lo] = 1 - (y - lo)
    w[np.arange(size), lo + 1] += y - lo
    return w


UP512 = bilinear(512)


def proposals(cfg, out, k=64):
    """Object proposals: boxes [b,k,4] rounded to the 0..1000 grid, scores [b,k], sorted by score."""
    extent = jnp.full((len(out["heat"]), 2), CANVAS, jnp.int32)
    boxes, scores = peaks(out["heat"], out["size"], out["offset"], k, extent, CANVAS)
    return jnp.round(boxes[:, 0]), scores[:, 0]


def full_masks(out, boxes):
    """Engine-equivalent [b,n,512,512] bool masks."""
    p = mask_probs(out, boxes) * support(boxes)
    m = jnp.einsum("ai,bnij,cj->bnac", UP512, p, UP512) >= .5
    c, b = jnp.arange(512) + .5, boxes * CANVAS / SCALE
    return m & ((c >= b[..., 1:2]) & (c <= b[..., 3:4]))[..., :, None] & ((c >= b[..., 0:1]) & (c <= b[..., 2:3]))[..., None, :]
