"""Empty pool tiles on which a trained model finds a panel, and as many random empty ones as a control.

    predict_onnx.py --arm X --kind yolo --weights X.onnx --split pool       # with the threshold already stored in arm.json
    mine_hard_negatives.py --arm X

Hard: no labelled panel, and at least the arm's presence area (chosen on val) predicted. Random: drawn with seed 0 from all empty pool tiles.
Writes splits/hard_negatives.txt, splits/random_negatives.txt and hard_negatives.csv into the pool folder, and a sheet of the largest
ones: photo on the left, the same photo with the outlined prediction on the right.
"""

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.eval import contract  # noqa: E402
from solar.eval.select import POOL, WORK, load_manifest  # noqa: E402

COLUMNS, CELL = 4, 384


def predicted_px(rows: pd.DataFrame, folder: Path) -> list[int]:
    def one(r):
        return int(contract.read_mask(folder / f"{r.sample_id}.png")[: int(r.valid_h), : int(r.valid_w)].sum())

    with ThreadPoolExecutor(4) as pool:
        return list(pool.map(one, rows.itertuples(index=False)))


def pick(rows: pd.DataFrame, min_px: int, seed: int = 0) -> tuple[pd.DataFrame, list[str]]:
    """Hard tiles, largest first, and equally many random ids from the same empty tiles (``rows`` needs sample_id, has_panel, pred_px)."""
    empty = rows[~rows["has_panel"].astype(bool)]
    hard = empty[empty["pred_px"] >= min_px].sort_values(["pred_px", "sample_id"], ascending=[False, True])
    return hard, sorted(random.Random(seed).sample(sorted(empty["sample_id"]), len(hard)))


def sheet(hard: pd.DataFrame, pool: Path, folder: Path) -> np.ndarray:
    cells = []
    for n, r in enumerate(hard.itertuples(index=False), 1):
        photo = cv2.imread(str(pool / "images/pool" / f"{r.sample_id}.png"))
        mask = contract.read_mask(folder / f"{r.sample_id}.png").astype(np.uint8)
        drawn = photo.copy()
        cv2.drawContours(drawn, cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], -1, (0, 0, 255), 2)
        pair = np.concatenate([cv2.resize(p, (CELL, CELL), interpolation=cv2.INTER_AREA) for p in (photo, drawn)], 1)
        title = np.full((26, pair.shape[1], 3), 255, np.uint8)
        cv2.putText(title, f"{n}  {r.sample_id}  {r.pred_px} px  score {r.score:.2f}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cells.append(cv2.copyMakeBorder(np.concatenate([title, pair]), 0, 8, 0, 8, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    cells += [np.full_like(cells[0], 255)] * (-len(cells) % COLUMNS)
    return np.concatenate([np.concatenate(cells[i : i + COLUMNS], 1) for i in range(0, len(cells), COLUMNS)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--pool", type=Path, default=POOL)
    ap.add_argument("--root", type=Path, default=WORK)
    ap.add_argument("--show", type=int, default=60)
    args = ap.parse_args()
    info = contract.read_arm(args.arm, args.root)
    contract.check_settings(info, ["pool"])
    folder, meta = contract.arm_dir(args.arm, args.root) / "pool", contract.read_meta(args.arm, "pool", args.root)
    rows = load_manifest(args.pool)
    rows = rows[rows["split"] == "pool"].reset_index(drop=True)
    rows["pred_px"] = predicted_px(rows, folder)
    rows["score"] = [max((i["score"] for i in meta[s].get("instances", [])), default=0.0) for s in rows["sample_id"]]
    area = int(info["thresholds"]["presence_min_area_px"])
    hard, control = pick(rows, area)
    (args.pool / "splits" / "hard_negatives.txt").write_text("\n".join(sorted(hard["sample_id"])) + "\n")
    (args.pool / "splits" / "random_negatives.txt").write_text("\n".join(control) + "\n")
    hard[["sample_id", "origin_id", "city", "pred_px", "score"]].to_csv(args.pool / "hard_negatives.csv", index=False)
    out = args.root / "results" / f"hard_negatives__{args.arm}.jpg"
    cv2.imwrite(str(out), sheet(hard.head(args.show), args.pool, folder), [cv2.IMWRITE_JPEG_QUALITY, 85])
    q = [0, 10, 25, 50, 75, 90, 100]
    print(json.dumps({
        "pool": len(rows), "empty": int((~rows["has_panel"].astype(bool)).sum()), "min_px": area, "hard": len(hard),
        "hard_by_city": hard["city"].value_counts().to_dict(), "images_with_a_hard_tile": int(hard["origin_id"].nunique()),
        "predicted_px_percentiles": dict(zip(q, np.percentile(hard["pred_px"], q).round().astype(int).tolist())),
        "share_of_false_px_in_largest_60": round(float(hard["pred_px"].head(60).sum() / hard["pred_px"].sum()), 3),
        "random_that_are_also_hard": len(set(control) & set(hard["sample_id"])), "sheet": str(out)}, indent=1))


if __name__ == "__main__":
    main()
