"""Images on the Modal volume: packs/<split>/<key>.tar and, uploaded after it, <key>.json with each member's position.

    python -m solar.mirage_modal.store --split val --split test

Only RGB images of the rows chosen by solar/eval/select.py are uploaded: no masks, labels or manifest. They are
lossless WebP, checked after encoding; the index also holds a hash of the decoded pixels, which the worker checks again.
Rerun after a failure or a dataset change: rows already on the volume with the same source file size are skipped.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing as mp
import tarfile
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

VOLUME = "solar-mirage-eval"


def pixel_hash(rgb: np.ndarray) -> str:
    return hashlib.sha256(rgb.tobytes()).hexdigest()[:16]


def encode(path: str) -> tuple[bytes, str]:
    rgb = np.asarray(Image.open(path).convert("RGB"))
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, "WEBP", lossless=True, quality=30, method=1)
    if not np.array_equal(np.asarray(Image.open(io.BytesIO(buffer.getvalue())).convert("RGB")), rgb):
        raise RuntimeError(f"{path}: WebP is not lossless")
    return buffer.getvalue(), pixel_hash(rgb)


def read_index(volume, split: str) -> dict:
    """{sample_id: {tar, offset, size, pixels, source_bytes}} of every complete tar of a split."""
    from modal.exception import NotFoundError
    try:
        paths = [e.path for e in volume.listdir(f"packs/{split}") if e.path.endswith(".json")]
    except (NotFoundError, FileNotFoundError):
        return {}
    out = {}
    with ThreadPoolExecutor(8) as pool:
        for part in pool.map(lambda p: json.loads(b"".join(volume.read_file(p))), paths):
            out |= part
    return out


def local_images(split: str, ids=None, limit=None) -> dict:
    """{sample_id: image path} of the usable rows of a split, in the shared selection's order."""
    from solar.eval.select import DATASET, select
    rows = select(split)["sample_id"]
    if ids is not None:
        unknown = set(ids) - set(rows)
        if unknown:
            raise SystemExit(f"{len(unknown)} ids are not usable {split} rows, e.g. {sorted(unknown)[:3]}")
        rows = rows[rows.isin(set(ids))]
    if limit:
        rows = rows.head(limit)
    return {i: DATASET / "images" / split / f"{i}.png" for i in rows}


def available(volume, split: str, images: dict) -> dict:
    index = read_index(volume, split)
    return {i: index[i] for i, path in images.items() if i in index and index[i]["source_bytes"] == path.stat().st_size}


def upload(volume, split: str, images: dict, per_tar: int = 700, workers: int = 2) -> int:
    have = available(volume, split, images)
    todo = [(i, p) for i, p in images.items() if i not in have]
    print(f"{split}: {len(images)} rows, {len(have)} on the volume, {len(todo)} to upload", flush=True)
    began, sent = time.time(), 0

    def send(tar: Path, index: Path, key: str):
        # Two batches: the index appears only when its tar is complete.
        for path, name in ((tar, f"{key}.tar"), (index, f"{key}.json")):
            for attempt in range(5):
                try:
                    with volume.batch_upload(force=True) as batch:
                        batch.put_file(path, f"/packs/{split}/{name}")
                    break
                except Exception as error:  # messages can contain signed URLs: print the type only
                    print(f"{name}: attempt {attempt + 1} failed ({type(error).__name__})", flush=True)
                    if attempt == 4:
                        raise SystemExit("upload failed; rerun the same command to continue") from None
                    time.sleep(10 * (attempt + 1))
        size = tar.stat().st_size
        tar.unlink()
        index.unlink()
        return size

    # One tar is encoded while the previous one is uploaded, so at most two are on the local disk.
    with tempfile.TemporaryDirectory() as tmp, mp.get_context("spawn").Pool(workers) as pool, ThreadPoolExecutor(1) as sender:
        pending = None
        for start in range(0, len(todo), per_tar):
            chunk = todo[start:start + per_tar]
            sizes = [p.stat().st_size for _, p in chunk]
            key = hashlib.sha256(repr([(i, s) for (i, _), s in zip(chunk, sizes)]).encode()).hexdigest()[:16]
            tar_path, index_path, index = Path(tmp) / f"{key}.tar", Path(tmp) / f"{key}.json", {}
            with tarfile.open(tar_path, "w", format=tarfile.USTAR_FORMAT) as tar:
                for (i, _), source, (data, pixels) in zip(chunk, sizes, pool.imap(encode, [str(p) for _, p in chunk], 8)):
                    info = tarfile.TarInfo(f"{i}.webp")
                    info.size, info.mode = len(data), 0o644
                    index[i] = {"tar": f"packs/{split}/{key}.tar", "offset": tar.offset + tarfile.BLOCKSIZE, "size": len(data),
                                "pixels": pixels, "source_bytes": source}
                    tar.addfile(info, io.BytesIO(data))
            index_path.write_text(json.dumps(index))
            if pending:
                sent += pending.result()
                print(f"{split}: {start}/{len(todo)} rows, {sent / 1e6:.0f} MB, {sent / 1e6 / (time.time() - began):.1f} MB/s", flush=True)
            pending = sender.submit(send, tar_path, index_path, key)
        if pending:
            sent += pending.result()
    print(f"{split}: uploaded {sent / 1e6:.0f} MB in {time.time() - began:.0f} s", flush=True)
    return sent


def main():
    import modal
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", action="append", required=True, choices=["val", "test", "test_full"])
    p.add_argument("--ids-file", type=Path, help="only these sample ids, one per line")
    p.add_argument("--limit", type=int)
    p.add_argument("--volume", default=VOLUME)
    p.add_argument("--per-tar", type=int, default=700)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    volume = modal.Volume.from_name(a.volume, create_if_missing=True)
    ids = a.ids_file.read_text().split() if a.ids_file else None
    for split in a.split:
        images = local_images(split, ids, a.limit)
        upload(volume, split, images, a.per_tar, a.workers)
        missing = len(images) - len(available(volume, split, images))
        if missing:
            raise SystemExit(f"{split}: {missing} rows are still missing")


if __name__ == "__main__":
    main()
