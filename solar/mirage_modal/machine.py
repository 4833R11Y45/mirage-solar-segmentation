"""How much Mirage's masks depend on the machine: prediction folders of one arm made on different machines, on the same val rows.

    python -m solar.mirage_modal.machine --root <folder with preds/> --ids-file ids.txt --reference pinned --variants a b c

Every folder is <root>/preds/<name>/val. Pixel IoU uses the project's scorer, pooled over all rows.
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from solar.eval import contract
from solar.eval.metrics import pixel_metrics
from solar.eval.score import score_split
from solar.eval.select import DATASET, select


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--ids-file", type=Path, required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--variants", nargs="+", required=True)
    p.add_argument("--draws", type=int, default=2000)
    a = p.parse_args()
    rows = select("val")
    rows = rows[rows.sample_id.isin(set(a.ids_file.read_text().split()))].reset_index(drop=True)
    names = [a.reference, *a.variants]
    masks = {n: np.stack([contract.read_mask(a.root / "preds" / n / "val" / f"{i}.png") for i in rows.sample_id]) for n in names}
    pixels = {n: score_split(rows, n, "val", DATASET, a.root, workers=2)[["tp", "fp", "fn"]].to_numpy() for n in names}
    iou = lambda s: pixel_metrics(dict(zip(("tp", "fp", "fn"), s)))["iou"]  # noqa: E731
    draws = np.random.default_rng(0).integers(0, len(rows), (a.draws, len(rows)))
    out = {"rows": len(rows), "iou_vs_truth": {n: round(iou(pixels[n].sum(0)), 4) for n in names}, "change_vs_reference": {}, "pairs": {}}
    for n in a.variants:
        d = [iou(pixels[n][k].sum(0)) - iou(pixels[a.reference][k].sum(0)) for k in draws]
        out["change_vs_reference"][n] = {"iou": round(iou(pixels[n].sum(0)) - iou(pixels[a.reference].sum(0)), 4),
                                         "interval95": np.percentile(d, [2.5, 97.5]).round(4).tolist()}
    for x, y in combinations(names, 2):
        both, either = (masks[x] & masks[y]).sum((1, 2)), (masks[x] | masks[y]).sum((1, 2))
        some = either > 0
        out["pairs"][f"{x} | {y}"] = {
            "tiles_differing": int((both != either).sum()), "tiles_with_a_mask": int(some.sum()),
            "mean_iou_all_tiles": round(float(np.where(some, both / np.maximum(either, 1), 1).mean()), 4),
            "mean_iou_tiles_with_a_mask": round(float((both[some] / either[some]).mean()), 4),
            "found_by_one_only": int((masks[x].any((1, 2)) != masks[y].any((1, 2))).sum())}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
