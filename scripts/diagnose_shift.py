"""Is an arm's mask systematically offset? Pixel IoU on val with the prediction moved by -1, 0 or +1 px in x and y.

    diagnose_shift.py --arm X [--limit N]

If the best shift is not (0, 0), or IoU is lopsided around it, the arm has a sub-pixel or one-pixel offset
(resizing convention, box rounding) or the labels do. Compare several arms to tell the two apart: a label
offset shows in all of them. Diagnostic only; nothing is corrected and test is never read.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.eval import contract  # noqa: E402
from solar.eval.select import DATASET, SOURCES, WORK, select  # noqa: E402

SHIFTS = [(dx, dy) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]


def shift_counts(gt: np.ndarray, pred: np.ndarray, valid_w: int, valid_h: int) -> np.ndarray:
    """(9, 2) intersection and union per shift, over the valid extent without a 1 px border, so that every
    shift is scored on the same ground-truth pixels."""
    g = gt[1 : valid_h - 1, 1 : valid_w - 1]
    out = []
    for dx, dy in SHIFTS:
        p = pred[1 - dy : valid_h - 1 - dy, 1 - dx : valid_w - 1 - dx]
        out.append((np.count_nonzero(g & p), np.count_nonzero(g | p)))
    return np.array(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--root", type=Path, default=WORK)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    total = {s: np.zeros((9, 2), int) for s in SOURCES}
    for r in select("val", args.dataset, args.limit).itertuples():
        gt = contract.read_mask(args.dataset / "masks" / "val" / f"{r.sample_id}.png")
        pred = contract.read_mask(contract.arm_dir(args.arm, args.root) / "val" / f"{r.sample_id}.png")
        total[r.source] += shift_counts(gt, pred, int(r.valid_w), int(r.valid_h))
    total["all"] = sum(total[s] for s in SOURCES)
    out = {}
    for name, c in total.items():
        iou = c[:, 0] / np.maximum(c[:, 1], 1)
        out[name] = {"iou_by_dy_dx": np.round(iou.reshape(3, 3), 4).tolist(), "best_shift_dx_dy": SHIFTS[int(iou.argmax())],
                     "gain_over_no_shift": round(float(iou.max() - iou[4]), 4)}
    contract.write_json(args.root / "results" / f"{args.arm}__val.shift.json", out)
    for name, v in out.items():
        print(name, json.dumps(v))


if __name__ == "__main__":
    main()
