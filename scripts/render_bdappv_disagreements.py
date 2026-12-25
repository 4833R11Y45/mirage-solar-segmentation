"""Same installation in both providers where only one has a mask: do the "negatives" show panels?

Top row: provider with the mask, outlined. Bottom row: the provider labelled negative.
"""

import argparse
import io
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.data import bdappv  # noqa: E402
from solar.data.common import write_png  # noqa: E402
from solar.data.qa import outline  # noqa: E402


def fetch(provider: str, ids: set[str]) -> dict:
    out = {}
    for f in bdappv.parquet_files(provider):
        if not f.name.startswith("test"):
            continue
        pf = pq.ParquetFile(f, buffer_size=1 << 20)
        for b in pf.iter_batches(batch_size=32, columns=["identifiant", "image", "mask"]):
            for r in b.to_pylist():
                if r["identifiant"] in ids:
                    img = np.asarray(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB"))
                    m = r["mask"] and r["mask"]["bytes"]
                    out[r["identifiant"]] = (img, np.asarray(Image.open(io.BytesIO(m)).convert("L")) if m else None)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="dataset folder; files go to its qa/")
    ap.add_argument("--n", type=int, default=10)
    args = ap.parse_args()
    qa = args.out.expanduser() / "qa"
    qa.mkdir(parents=True, exist_ok=True)
    idx = bdappv.load_index()
    idx = idx[idx.split == "test"].pivot(index="identifiant", columns="provider", values="has_mask").dropna()
    picks = {}
    for pos, neg in (("google", "ign"), ("ign", "google")):
        pool = sorted(idx.index[idx[pos].astype(bool) & ~idx[neg].astype(bool)])
        print(f"test: mask in {pos}, none in {neg}: {len(pool)}")
        picks[pos, neg] = random.Random(0).sample(pool, min(args.n, len(pool)))
    ids = {i for v in picks.values() for i in v}
    images = {p: fetch(p, ids) for p in bdappv.PROVIDERS}
    for (pos, neg), names in picks.items():
        cols = []
        for i in names:
            top = outline(*images[pos][i])
            cv2.putText(top, i, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1)
            cols.append(np.vstack([top, images[neg][i][0]]))
        half = (len(cols) + 1) // 2
        for k, part in enumerate((cols[:half], cols[half:]), 1):
            write_png(qa / f"bdappv_mask_only_in_{pos}_{k}.png", np.hstack(part))


if __name__ == "__main__":
    main()
