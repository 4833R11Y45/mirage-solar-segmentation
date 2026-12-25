"""What a pack contains, independent of how it is encoded: hashes of decoded images and masks, labels and manifest.

Image encoders may write different bytes for the same pixels (other library build or CPU), so the hash of the tar only
shows that two packs are the same file. ``content_sha256`` shows that they hold the same data.
"""

from __future__ import annotations

import hashlib
import io
import json
import tarfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image


def describe(job: tuple[str, int, int, str]) -> str:
    """Pixels are hashed with their shape; other files as they are."""
    path, offset, size, name = job
    with open(path, "rb") as f:
        f.seek(offset)
        data = f.read(size)
    if name.endswith((".png", ".webp")):
        image = Image.open(io.BytesIO(data))
        a = np.asarray(image.convert("RGB") if "/images/" in name else image)
        return f"{a.shape} {a.dtype} {hashlib.sha256(a.tobytes()).hexdigest()}"
    return hashlib.sha256(data).hexdigest()


def tar_contents(tar: Path, workers: int = 4) -> dict[str, str]:
    """Member name without image suffix -> description, except pack.json, which describes the pack itself."""
    with tarfile.open(tar, "r:") as t:
        jobs = [(str(tar), m.offset_data, m.size, m.name) for m in t if m.isfile() and not m.name.endswith("/pack.json")]
    with ProcessPoolExecutor(workers) as pool:
        found = list(pool.map(describe, jobs, chunksize=64))
    out = {name.removesuffix(".webp").removesuffix(".png") if "/images/" in name else name: d for (_, _, _, name), d in zip(jobs, found)}
    if len(out) != len(jobs):
        raise RuntimeError(f"{tar}: a member occurs twice")
    return out


def content_sha256(contents: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(sorted(contents.items())).encode()).hexdigest()
