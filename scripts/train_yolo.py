"""Fine-tune YOLO26n-seg on train, select the epoch on val. Never reads test."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.baselines import yolo  # noqa: E402
from solar.eval.select import DATASET, POOL  # noqa: E402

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
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--jitter", type=float, default=0.0, help="chance of a random zoom and shift with mirrored borders per image")
    how.add_argument("--stock", action="store_true", help="leave all augmentation settings and the learning-rate schedule at the defaults of Ultralytics")
    ap.add_argument("--limit-train", type=int)
    ap.add_argument("--limit-val", type=int)
    ap.add_argument("--max-minutes", type=float)
    ap.add_argument("--ids", type=Path, help="train only on the samples listed in this file, one id per line")
    ap.add_argument("--epoch-images", type=int, help="repeat the training images so that an epoch has this many")
    ap.add_argument("--extra-ids", type=Path, help="also train on these tiles of the pool, one id per line (mine_hard_negatives.py)")
    ap.add_argument("--pool", type=Path, default=POOL, help="folder made by build_bradbury_pool.py")
    args = vars(ap.parse_args())
    args["ids"] = args["ids"].read_text().split() if args["ids"] else None
    args["extra_ids"] = args["extra_ids"].read_text().split() if args["extra_ids"] else None
    print(json.dumps(yolo.train(**args)))
