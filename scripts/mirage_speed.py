"""Seconds per training step and GPU memory for head-only and head+encoder, on synthetic batches (no dataset needed)."""
import os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jax, jax.numpy as jnp, numpy as np
from flax.traverse_util import flatten_dict, unflatten_dict
from solar.mirage.data import PUBLISHED_CKPT
from solar.mirage.losses import WEIGHTS, losses
from solar.mirage.model import dense, encode, load
params, cfg = load(PUBLISHED_CKPT); flat = {"/".join(k): v for k, v in flatten_dict(params).items()}; rng = np.random.default_rng(0)
for scope in ("head", "encoder"):
    for batch in (16, 32):
        t = {k: v for k, v in flat.items() if k.startswith("dense/") or (scope == "encoder" and k.startswith(("stem/", "body_", "top_", "enc_norm/", "level_")))}
        rest = {k: v for k, v in flat.items() if k not in t and k.startswith(("dense/", "stem/", "body_", "top_", "enc_norm/", "level_", "registers", "pe_gate"))}
        def loss(t, rest, b):
            q = unflatten_dict({tuple(k.split("/")): v for k, v in {**rest, **t}.items()}); f = encode(cfg, q, b[0])
            return losses(dense(cfg, q["dense"], jax.lax.stop_gradient(f) if scope == "head" else f), *b[1:], WEIGHTS, 0.0)[0]
        step = jax.jit(lambda t, rest, b: jax.tree.map(lambda p, g: p - 1e-9 * g, t, jax.grad(loss)(t, rest, b)))
        box = np.zeros((batch, 64, 4), np.float32); box[:, :3] = [400, 400, 600, 600]; used = np.zeros((batch, 64), np.float32); used[:, :3] = 1
        b = (rng.integers(0, 256, (batch, 512, 512, 3), np.uint8), box, used, np.tile(np.r_[0, 1, 2, [63] * 7].astype(np.int32), (batch, 1)), np.zeros((batch, 10, 256, 256), np.float32))
        try:
            began = time.time(); t = jax.block_until_ready(step(t, rest, b)); compiled = time.time() - began; began = time.time()
            for _ in range(20): t = step(t, rest, b)
            jax.block_until_ready(t); s = (time.time() - began) / 20
            print(f"{scope:8} batch {batch}: {s:.3f} s/step, {batch / s:.0f} tiles/s, compile {compiled:.0f} s, peak {jax.devices()[0].memory_stats()['peak_bytes_in_use'] >> 20} MB", flush=True)
        except Exception as e: print(scope, batch, "failed:", str(e)[:120], flush=True)
