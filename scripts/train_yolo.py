"""Fine-tune YOLO26n-seg on train, select the epoch on val. Never reads test."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.baselines import yolo  # noqa: E402
from solar.eval.select import DATASET  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--out", type=Path, required=True, help="run directory: weights/best.pt, results.csv, summary.json")
    ap.add_argument("--layout", type=Path, required=True, help="where to build the filtered symlink layout (recreated)")
    ap.add_argument("--pretrained", default=yolo.PRETRAINED)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", help="cpu or a CUDA index")
    ap.add_argument("--jitter", type=float, default=0.0, help="chance of a random zoom and shift with mirrored borders per image")
    ap.add_argument("--limit-train", type=int)
    ap.add_argument("--limit-val", type=int)
    ap.add_argument("--max-minutes", type=float)
    ap.add_argument("--ids", type=Path, help="train only on the samples listed in this file, one id per line")
    ap.add_argument("--epoch-images", type=int, help="repeat the training images so that an epoch has this many")
    args = vars(ap.parse_args())
    args["ids"] = args["ids"].read_text().split() if args["ids"] else None
    print(json.dumps(yolo.train(**args)))
