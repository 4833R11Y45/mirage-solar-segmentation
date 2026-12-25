"""Contact sheet of the largest BDAPPV false positives of an arm, to judge how many are real panels without a label.

    review_false_positives.py --arm segformer_b0_jit_onnx_fp32

BDAPPV photos are centred on one annotated installation; panels on neighbouring roofs are often not annotated. A model that
finds them is charged a false positive. Blobs are 8-connected components of prediction without ground truth within
``--margin`` px, so ragged edges of annotated panels do not count. Writes <root>/results/fp_review/<arm>.png and .csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.eval import contract  # noqa: E402
from solar.eval.metrics import components  # noqa: E402
from solar.eval.select import DATASET, WORK, image_path, select  # noqa: E402

VIEW, CROP = 256, 160


def blobs(gt: np.ndarray, pred: np.ndarray, margin: int) -> list[tuple[int, np.ndarray]]:
    """(area, label mask) of predicted components that do not come within ``margin`` px of ground truth."""
    near = cv2.dilate(gt.astype(np.uint8), np.ones((2 * margin + 1,) * 2, np.uint8)) > 0
    labels = components(pred)
    touching = set(np.unique(labels[near]))
    return [(int((labels == k).sum()), labels == k) for k in range(1, labels.max() + 1) if k not in touching]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--count", type=int, default=40)
    ap.add_argument("--margin", type=int, default=8)
    ap.add_argument("--root", type=Path, default=WORK)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    args = ap.parse_args()
    rows = select("test", args.dataset)
    rows = rows[rows["source"].str.startswith("bdappv")]
    found, folder = [], contract.arm_dir(args.arm, args.root) / "test"
    for r in rows.itertuples():
        gt, pred = contract.read_mask(args.dataset / "masks" / "test" / f"{r.sample_id}.png"), contract.read_mask(folder / f"{r.sample_id}.png")
        for area, blob in blobs(gt, pred, args.margin):
            y, x = np.argwhere(blob).mean(0)
            found.append({"sample_id": r.sample_id, "source": r.source, "has_label": bool(r.has_panel), "area_px": area, "x": round(x), "y": round(y)})
    table = pd.DataFrame(found).sort_values(["area_px", "sample_id"], ascending=[False, True]).reset_index(drop=True)
    top = table.drop_duplicates("sample_id").head(args.count).reset_index(drop=True)  # one blob per photo
    cells = []
    for i, r in top.iterrows():
        rgb = cv2.imread(str(image_path(args.dataset, "test", r.sample_id)))
        gt, pred = contract.read_mask(args.dataset / "masks" / "test" / f"{r.sample_id}.png"), contract.read_mask(folder / f"{r.sample_id}.png")
        x0, y0 = (int(np.clip(v - CROP // 2, 0, 512 - CROP)) for v in (r.x, r.y))
        marked = rgb.copy()
        for mask, colour in ((gt, (0, 255, 0)), (pred, (0, 0, 255))):
            cv2.drawContours(marked, cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, colour, 2)
        cv2.rectangle(marked, (x0, y0), (x0 + CROP, y0 + CROP), (0, 255, 255), 2)
        close = cv2.resize(rgb[y0 : y0 + CROP, x0 : x0 + CROP], (VIEW, VIEW), interpolation=cv2.INTER_CUBIC)
        pair = np.hstack([cv2.resize(marked, (VIEW, VIEW), interpolation=cv2.INTER_AREA), close])
        bar = np.full((22, pair.shape[1], 3), 255, np.uint8)
        cv2.putText(bar, f"{i + 1}  {r.sample_id}  {r.area_px} px" + ("" if r.has_label else "  (no label in photo)"), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        cells.append(np.vstack([bar, pair]))
    while len(cells) % 4:
        cells.append(np.full_like(cells[0], 255))
    out = args.root / "results" / "fp_review"
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{args.arm}.png"), np.vstack([np.hstack(cells[i : i + 4]) for i in range(0, len(cells), 4)]))
    top.to_csv(out / f"{args.arm}.csv", index_label="rank")
    print(f"{len(table)} blobs in {table['sample_id'].nunique()} photos, {table['area_px'].sum()} px; the {len(top)} shown hold {top['area_px'].sum()} px")
    print("green: ground truth, red: prediction, yellow: the area shown enlarged on the right")


if __name__ == "__main__":
    main()
