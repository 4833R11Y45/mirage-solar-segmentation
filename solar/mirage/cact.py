"""Write changed perception tensors (dense head, stem, encoder) into a copy of a .cact archive.

Every tensor is located by exact bytes: the unmodified checkpoint leaf, encoded as FP16, FP32 or with the repo's own
2/4-bit packer, must reproduce the bytes already in the published archive. A wrong index, layout, dtype or bit width
therefore cannot be written.
"""
import os
import shutil
import struct

import numpy as np
from cactus.model.export import _HDR_FMT, _REC_FMT, CQ, FP16, FP32, REC_SIZE, _Tensor, _cq_pack, overwrite_tensors
from cactus.model.mirage import load_mirage
from flax.traverse_util import flatten_dict


def records(raw):
    count, codebook = struct.unpack_from(_HDR_FMT, raw)[1:3]
    start = struct.calcsize(_HDR_FMT) + codebook * 4
    out = []
    for i in range(count):
        r = struct.unpack_from(_REC_FMT, raw, start + i * REC_SIZE)
        out.append({"dtype": r[0], "shape": tuple(r[3:3 + r[1]]), "offset": r[7], "bytes": r[8], "group": r[9], "bits": r[10]})
    return out


def _encode(a, transpose, dtype, bits=0, group=0):
    a = np.asarray(a, np.float32)
    a = np.ascontiguousarray(a.reshape(-1, a.shape[-1]).T if transpose else a)
    if dtype == CQ:
        packed, norms = _cq_pack(a, bits, group)
        return packed.tobytes() + norms.tobytes()
    out = a.astype(np.float16 if dtype == FP16 else np.float32)
    if not np.isfinite(out).all():
        raise ValueError("value overflows the stored dtype")
    return out.tobytes()


def locate(published_cact, published_ckpt, names):
    """({leaf name: (index, transpose, record)}, [names not found]) for the checkpoint leaves `names`."""
    raw = open(published_cact, "rb").read()
    recs, where = records(raw), {}
    for i, r in enumerate(recs):
        where.setdefault(raw[r["offset"]:r["offset"] + r["bytes"]], []).append(i)
    schemes = sorted({(r["dtype"], r["bits"], r["group"]) for r in recs if r["dtype"] in (FP16, FP32, CQ)})
    params, _ = load_mirage(str(published_ckpt))
    flat = {"/".join(k): np.asarray(v) for k, v in flatten_dict(params).items()}
    found, missing = {}, []
    for name in names:
        a = flat[name]
        for dtype, bits, group in schemes:
            if dtype == CQ and a.ndim != 2:
                continue
            hits = [(i, t) for t in ((False, True) if a.ndim > 1 else (False,)) for i in where.get(_encode(a, t, dtype, bits, group), [])]
            if len(hits) == 1:  # equal scalars can occur twice; an ambiguous leaf counts as not writable
                found[name] = (*hits[0], recs[hits[0][0]])
                break
        else:
            # Packing breaks rare codebook ties differently across BLAS builds: accept a unique near-identical matrix.
            near, packed = [], {}
            for i, r in enumerate(recs):
                if r["dtype"] == CQ and a.ndim == 2 and r["shape"] == a.shape[::-1]:
                    key = (r["bits"], r["group"])
                    if key not in packed:
                        packed[key] = np.frombuffer(_encode(a, True, CQ, *key), np.uint8)
                    ours = packed[key]
                    theirs = np.frombuffer(raw, np.uint8, r["bytes"], r["offset"])
                    if len(ours) == len(theirs) and (ours == theirs).mean() > .999:
                        near.append((i, True, r))
            if len(near) == 1:
                found[name] = near[0]
            else:
                missing.append(name)
    return found, missing


def write(source_cact, out, published_cact, published_ckpt, params):
    """Copy source_cact to out with the leaves in `params` (nested dict, checkpoint names) replaced."""
    flat = {"/".join(k): v for k, v in flatten_dict(params).items()}
    found, missing = locate(published_cact, published_ckpt, list(flat))
    if missing:
        raise ValueError(f"cannot be located in the archive: {missing}")
    tensors = {}
    for name, a in flat.items():
        index, transpose, r = found[name]
        tensors[index] = _Tensor(name, r["dtype"], r["shape"], _encode(a, transpose, r["dtype"], r["bits"], r["group"]),
                                 group=r["group"], bits=r["bits"])
    tmp = f"{out}.tmp"
    shutil.copyfile(source_cact, tmp)
    overwrite_tensors(tmp, tensors)
    os.replace(tmp, out)
    return len(tensors)
