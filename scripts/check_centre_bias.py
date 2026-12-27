"""Does a model look for the panel or for the middle of the photo? A few Google test photos, each changed in ways that move the panel or hide the frame.

    check_centre_bias.py --kind yolo --weights X.onnx [Y.onnx ...]

60 random test photos with a panel (seed 0). The threshold is 0.25 for every model, not the one chosen on val, so the "original" row differs a little
from the benchmark. A photo counts as hit when more than 30% of the labelled panel is found. Diagnostic only; nothing is chosen with it.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.baselines.data import read_rgb  # noqa: E402
from solar.baselines.runtime import Predictor  # noqa: E402
from solar.eval import contract  # noqa: E402
from solar.eval.select import DATASET, image_path, select  # noqa: E402
from solar.eval.shift import OFFSET, shifted  # noqa: E402
from solar.tiling import TILE  # noqa: E402

GREY, CROP = 114, 320


def moved_flat(a: np.ndarray, value: int) -> np.ndarray:
    out = np.full_like(a, value if a.ndim == 3 else 0)
    out[OFFSET:, OFFSET:] = a[:-OFFSET, :-OFFSET]
    return out


def ring(a: np.ndarray) -> np.ndarray:
    return np.pad(a[OFFSET:-OFFSET, OFFSET:-OFFSET], ((OFFSET, OFFSET),) * 2 + ((0, 0),) * (a.ndim - 2), mode="reflect")


def crop(a: np.ndarray, at: int) -> np.ndarray:
    part = a[at : at + CROP, at : at + CROP]
    big = cv2.resize(part.astype(np.uint8), (TILE, TILE), interpolation=cv2.INTER_NEAREST if a.ndim == 2 else cv2.INTER_LINEAR)
    return big.astype(a.dtype)


VIEWS = {
    "original": lambda a: a,
    f"moved by {OFFSET} px, mirrored border": shifted,
    f"moved by {OFFSET} px, black border": lambda a: moved_flat(a, 0),
    f"moved by {OFFSET} px, grey border": lambda a: moved_flat(a, GREY),
    "centred, mirrored ring around it": ring,
    f"{CROP} px crop from the centre, enlarged": lambda a: crop(a, (TILE - CROP) // 2),
    f"{CROP} px crop from the corner, enlarged": lambda a: crop(a, 0),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", default="yolo", choices=("segformer", "yolo"))
    ap.add_argument("--weights", type=Path, nargs="+", required=True)
    ap.add_argument("--threshold", type=float, default=0.25)
    ap.add_argument("--photos", type=int, default=60)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--threads", type=int)
    args = ap.parse_args()
    rows = select("test", args.dataset)
    rows = rows[(rows["source"] == "bdappv_google") & rows["has_panel"]].sample(args.photos, random_state=0)
    for weights in args.weights:
        predict = Predictor(args.kind, weights, args.threshold, threads=args.threads)
        counts, hits = {k: np.zeros(3) for k in VIEWS}, dict.fromkeys(VIEWS, 0)
        for sid in rows["sample_id"]:
            photo, truth = read_rgb(image_path(args.dataset, "test", sid)), contract.read_mask(args.dataset / "masks/test" / f"{sid}.png")
            for name, view in VIEWS.items():
                gt, pred = view(truth), predict(np.ascontiguousarray(view(photo)))
                tp = (gt & pred).sum()
                counts[name] += tp, (~gt & pred).sum(), (gt & ~pred).sum()
                hits[name] += int(tp > 0.3 * gt.sum())
        print(f"\n{weights.name}\n\n| input | IoU | photos with a hit |\n|---|---|---|")
        for name, c in counts.items():
            print(f"| {name} | {c[0] / c.sum():.3f} | {hits[name]} of {len(rows)} |")


if __name__ == "__main__":
    main()
