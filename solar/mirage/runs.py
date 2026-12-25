"""Load a training run's perception weights the way the engine will see them (FP16, 2-bit projections packed)."""
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from cactus.model.quantize import cq_quantize
from flax.traverse_util import flatten_dict, unflatten_dict

from .data import PUBLISHED_CKPT
from .model import load


def quantised(name):
    return name.startswith("top_") and "/self_attn/" in name and name.endswith("_proj/kernel")


def load_run(folder=None):
    """(params, cfg): the published checkpoint, with <folder>/params.safetensors on top when given."""
    params, cfg = load(PUBLISHED_CKPT)
    if folder:
        from safetensors.numpy import load_file
        flat = flatten_dict(params)
        for n, v in load_file(str(Path(folder) / "params.safetensors")).items():
            v = jnp.asarray(v)
            flat[tuple(n.split("/"))] = (jnp.swapaxes(cq_quantize(jnp.swapaxes(v, 0, 1), 2), 0, 1) if quantised(n)
                                         else jnp.asarray(np.asarray(v, np.float16), jnp.float32))
        params = unflatten_dict(flat)
    return params, cfg
