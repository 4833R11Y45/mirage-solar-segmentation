"""Nested small training sets for the few-label experiment: 100 images inside 500 inside 2,500.

    make_fewlabel_splits.py [--sizes 100 500 2500] [--seed 0]

Drawn from the usable train rows, in the proportions of the full training set for every source and for tiles with and without panels.
Writes <dataset>/splits/fewlabel_<n>.txt, one sample id per line, sorted. The same seed always gives the same files.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.data.common import write_atomic  # noqa: E402
from solar.eval.select import DATASET, select  # noqa: E402

SIZES = (100, 500, 2500)


def nested_subsets(rows: pd.DataFrame, sizes=SIZES, seed: int = 0) -> dict[int, list[str]]:
    """One fixed random order per (source, has_panel) group; size n takes the first ones of each, shared out by largest remainder."""
    rng = np.random.default_rng(seed)
    order = [list(rng.permutation(np.sort(g["sample_id"].to_numpy()))) for _, g in rows.groupby(["source", "has_panel"], sort=True)]
    total, out = sum(map(len, order)), {}
    for n in sizes:
        share = np.array([n * len(o) / total for o in order])
        take = np.floor(share).astype(int)
        take[np.argsort(-(share - take), kind="stable")[: n - take.sum()]] += 1
        out[n] = sorted(str(s) for o, k in zip(order, take) for s in o[:k])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--sizes", type=int, nargs="+", default=list(SIZES))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rows = select("train", args.dataset)
    for n, ids in nested_subsets(rows, args.sizes, args.seed).items():
        path = args.dataset / "splits" / f"fewlabel_{n}.txt"
        write_atomic(path, "\n".join(ids) + "\n")
        part = rows[rows["sample_id"].isin(ids)]
        print(path, len(part), part.groupby("source")["has_panel"].agg(["size", "mean"]).round(3).to_dict("index"))
    print("all train rows", len(rows), rows.groupby("source")["has_panel"].agg(["size", "mean"]).round(3).to_dict("index"))
