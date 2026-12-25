"""Example figure of the README: IGN test photos with the ground truth and the masks of the three main models.

    make_examples_figure.py [--seed 0] [--out docs/figures/examples_ign.png]

The tiles are drawn at random, not chosen by eye, from the BDAPPV IGN photos of the test split: four with panels, then one with panels on which
Mirage fails (IoU below 0.1), then one without panels. Only IGN photos are used (Etalab Open Licence 2.0); Google photos may not be redistributed.
Needs the dataset and the test predictions of the three arms. Prints the tiles and the IoU of each model.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from solar.eval import contract  # noqa: E402
from solar.eval.select import DATASET, WORK, image_path, select  # noqa: E402

ARMS = [("yolo26n_seg_jit_onnx_fp32", "YOLO26n-seg"), ("segformer_b0_jit_onnx_fp32", "SegFormer-B0"), ("mirage_ft", "Mirage, fine-tuned")]
FAIL, CELL, GAP, HEAD = 0.1, 224, 4, 26


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max((a | b).sum(), 1))


def cell(photo: np.ndarray, mask: np.ndarray | None, colour=(255, 40, 40)) -> np.ndarray:
    out = photo.copy()
    if mask is not None:
        out[mask] = (0.45 * out[mask] + 0.55 * np.array(colour)).astype(np.uint8)
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, colour, 2)
    return cv2.resize(out, (CELL, CELL), interpolation=cv2.INTER_AREA)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--root", type=Path, default=WORK)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--out", type=Path, default=ROOT / "docs/figures/examples_ign.png")
    args = ap.parse_args()

    rows = select("test", args.dataset)
    ids = sorted(rows[rows["source"] == "bdappv_ign"]["sample_id"])
    assert all(i.startswith("bdi_") for i in ids)
    scores = pd.read_csv(args.root / "results/mirage_ft__test.per_image.csv").set_index("sample_id").loc[ids]
    mirage = scores["tp"] / (scores["tp"] + scores["fp"] + scores["fn"]).clip(lower=1)
    positive = scores["gt_px"] > 0
    four = list(scores[positive].sample(4, random_state=args.seed).index)
    failed = scores[positive & (mirage < FAIL) & ~scores.index.isin(four)].sample(1, random_state=args.seed).index[0]
    empty = scores[~positive].sample(1, random_state=args.seed).index[0]

    meta = {arm: contract.read_meta(arm, "test", args.root) for arm, _ in ARMS}
    lines = []
    for sid in [*four, failed, empty]:
        photo = np.asarray(Image.open(image_path(args.dataset, "test", sid)).convert("RGB"))
        truth = np.asarray(Image.open(args.dataset / "masks/test" / f"{sid}.png")) > 0
        cells = [cell(photo, None), cell(photo, truth, (40, 220, 60))]
        found = []
        for arm, name in ARMS:
            mask = contract.read_prediction(contract.arm_dir(arm, args.root) / "test", sid, meta[arm][sid])[0] > 0
            cells.append(cell(photo, mask))
            found.append(f"{name} {iou(mask, truth):.2f}" if truth.any() else f"{name} {int(mask.sum())} px")
        print(sid, "|", ", ".join(found))
        lines.append(np.hstack([np.pad(c, ((0, GAP), (0, GAP), (0, 0)), constant_values=255) for c in cells]))
    head = np.full((HEAD, lines[0].shape[1], 3), 255, np.uint8)
    for k, name in enumerate(["Photo", "Ground truth", *(n for _, n in ARMS)]):
        cv2.putText(head, name, (k * (CELL + GAP) + 4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.vstack([head, *lines])).quantize(256, dither=Image.Dither.FLOYDSTEINBERG).save(args.out, optimize=True)
    print(args.out, args.out.stat().st_size // 1000, "kB")


if __name__ == "__main__":
    main()
