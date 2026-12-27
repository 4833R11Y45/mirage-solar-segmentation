"""Pack the usable rows of some splits into one tar for the Modal volume.

    pack_dataset.py --splits train val --out work/pack/solar512_trainval.tar

The tar holds images (lossless WebP by default: same pixels, smaller than the PNGs), masks, YOLO labels
and a manifest with only the packed rows, so a training container has no test data at all. ``--dataset <pool folder> --splits pool --ids hard.txt random.txt``
packs the extra tiles of the hard-negative runs; they are unpacked next to the dataset, into solar512_pool/.
``pack.json`` in the tar holds the row counts, the SHA-256 of that manifest and one over all masks and
labels. Cloud training copies it into the run's modal.json, which proves which labels the run used. The same
file with the SHA-256 of the tar is written next to the tar.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import multiprocessing as mp
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.eval.select import DATASET, load_manifest, select  # noqa: E402

NAME = "solar512_pack"  # top folder in the tar; the pool has its own, see modal_app.py


def encode(job: tuple[str, str]) -> bytes:
    path, fmt = job
    raw = Path(path).read_bytes()
    if fmt == "png":
        return raw
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    buf = io.BytesIO()
    image.save(buf, "WEBP", lossless=True, quality=30, method=1)
    if not np.array_equal(np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB")), np.asarray(image)):
        raise RuntimeError(f"{path}: WebP is not lossless")
    return buf.getvalue()


def file_sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--splits", nargs="+", default=["train", "val"], choices=("train", "val", "test", "pool"))
    ap.add_argument("--ids", type=Path, nargs="+", help="pack only the samples listed in these files")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--format", choices=("webp", "png"), default="webp")
    ap.add_argument("--limit", type=int, help="per split, for testing")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    manifest = load_manifest(args.dataset)
    rows = {s: select(s, limit=args.limit, manifest=manifest) for s in args.splits}
    if args.ids:
        wanted = {i for f in args.ids for i in f.read_text().split()}
        rows = {s: r[r["sample_id"].isin(wanted)] for s, r in rows.items()}
    ids = {i for r in rows.values() for i in r["sample_id"]}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp, t0, sizes = args.out.with_suffix(".partial"), time.time(), {}
    truth, top = hashlib.sha256(), "solar512_pool" if args.splits == ["pool"] else NAME

    def add(tar, name, data):
        info = tarfile.TarInfo(f"{top}/{name}")
        info.size, info.mode = len(data), 0o644
        tar.addfile(info, io.BytesIO(data))
        kind = name.split("/")[0]
        sizes[kind] = sizes.get(kind, 0) + len(data)

    with tarfile.open(tmp, "w") as tar, mp.get_context("spawn").Pool(args.workers) as pool:
        kept = manifest[manifest["sample_id"].isin(ids)]
        table = kept.to_csv(index=False).encode()
        add(tar, "manifest.csv", table)
        for split, r in rows.items():
            sids = r["sample_id"].tolist()
            jobs = [(str(args.dataset / "images" / split / f"{i}.png"), args.format) for i in sids]
            for sid, data in zip(sids, pool.imap(encode, jobs, chunksize=16)):
                add(tar, f"images/{split}/{sid}.{args.format}", data)
                mask = (args.dataset / "masks" / split / f"{sid}.png").read_bytes()
                label = (args.dataset / "yolo_seg" / "labels" / split / f"{sid}.txt").read_bytes()
                add(tar, f"masks/{split}/{sid}.png", mask)
                add(tar, f"yolo_seg/labels/{split}/{sid}.txt", label)
                for part in (sid.encode(), mask, label):
                    truth.update(hashlib.sha256(part).digest())
        info = {"rows": {k: len(v) for k, v in rows.items()}, "manifest_sha256": hashlib.sha256(table).hexdigest(),
                "masks_and_labels_sha256": truth.hexdigest(), "image_format": args.format}
        add(tar, "pack.json", json.dumps(info).encode())
    tmp.replace(args.out)
    info |= {"tar": str(args.out), "bytes": args.out.stat().st_size, "tar_sha256": file_sha256(args.out),
             "content_bytes": sizes, "seconds": round(time.time() - t0, 1)}
    args.out.with_suffix(".json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
