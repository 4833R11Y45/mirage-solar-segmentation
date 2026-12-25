"""Keep the published model's general abilities while it learns panels: on ordinary photos the trained model has to
give the same encoder features and dense-head outputs as the published one. No labels are used.

The decoder is not trained in this step. It reads the encoder features and the head features, so both are held in place."""
import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from .model import dense, encode


def photo(path, seed):
    """A random square crop (60-100% of the short side), flipped half of the time, at 512 px."""
    rng = np.random.default_rng(seed); rgb = Image.open(path).convert("RGB"); w, h = rgb.size
    s = max(1, int(min(w, h) * rng.uniform(.6, 1))); x, y = int(rng.integers(w - s + 1)), int(rng.integers(h - s + 1))
    out = np.asarray(rgb.resize((512, 512), Image.BILINEAR, box=(x, y, x + s, y + s)))
    return np.ascontiguousarray(out[:, ::-1] if rng.random() < .5 else out)


def loss(cfg, student, teacher, pixels):
    """student/teacher: assembled parameters. Every term is relative to the size of the published model's own values."""
    old = encode(cfg, teacher, pixels); want = jax.lax.stop_gradient({"enc": old[0], **dense(cfg, teacher["dense"], old)})
    new = encode(cfg, student, pixels); got = {"enc": new[0], **dense(cfg, student["dense"], new)}
    f = lambda d, k: d[k].astype(jnp.float32)
    same = lambda k: ((f(got, k) - f(want, k)) ** 2).mean() / (jnp.var(f(want, k)) + 1e-6)
    q, z = jax.nn.sigmoid(f(want, "heat")), f(got, "heat"); p = jax.nn.sigmoid(z)
    bce = -(q * jax.nn.log_sigmoid(z) + (1 - q) * jax.nn.log_sigmoid(-z)) + jax.scipy.special.xlogy(q, q) + jax.scipy.special.xlogy(1 - q, 1 - q)
    count = jnp.maximum((q[..., :1] > .3).sum(), 1.0)
    heat = ((p - q) ** 2 + .1 * jnp.maximum(p, q)) * bce                       # cells where neither sees anything hardly count
    at = q[..., :1] * (q[..., :1] > .1)                                         # boxes and mask coefficients only matter at objects
    near = lambda k: (at * jnp.abs(f(got, k) - f(want, k))).sum() / (at * jnp.abs(f(want, k))).sum().clip(1e-3)
    parts = {"k_enc": same("enc"), "k_feat": same("feat"), "k_protos": same("protos"), "k_heat": heat.sum() / count, "k_size": near("size"), "k_offset": near("offset"), "k_coef": near("coef")}
    return sum(parts.values()), parts
