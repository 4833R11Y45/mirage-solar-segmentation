"""Where the errors on the complete Bradbury GeoTIFFs come from: tiles without a panel against tiles with one.

    geotiff_breakdown.py [--arms a,b,c]

Needs the test and test_full predictions and the test results of each arm (evaluate.py --split test).
Writes <root>/results/geotiff_breakdown__test.md and .csv.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.eval import contract  # noqa: E402
from solar.eval.select import DATASET, WORK  # noqa: E402

ARMS = "yolo26n_seg_jit_onnx_fp32,yolo26n_seg_jit_onnx_int8,segformer_b0_jit_onnx_fp32,segformer_b0_jit_onnx_int8,mirage_ft,mirage_ft_jax"


def tiles(dataset):
    """Rows of every tile of the complete GeoTIFFs: the test_full split and the test tiles that lie in those images."""
    with open(dataset / "manifest.csv", newline="") as f:
        return [r for r in csv.DictReader(f) if r["split"] == "test_full" or (r["split"] == "test" and r["in_test_full"] == "True")]


def breakdown(arm, rows, root, dataset):
    px = {"empty": [0, 0, 0], "panel": [0, 0, 0]}  # tp, fp, fn
    n = {"empty": 0, "panel": 0}
    alarms = 0
    for r in rows:
        h, w = int(r["valid_h"]), int(r["valid_w"])
        truth = contract.read_mask(dataset / "masks" / r["split"] / f"{r['sample_id']}.png")[:h, :w]
        pred = contract.read_mask(root / "preds" / arm / r["split"] / f"{r['sample_id']}.png")[:h, :w]
        kind = "panel" if truth.any() else "empty"
        n[kind] += 1
        alarms += kind == "empty" and bool(pred.any())
        for i, v in enumerate(((truth & pred).sum(), (~truth & pred).sum(), (truth & ~pred).sum())):
            px[kind][i] += int(v)
    tp, fp, fn = (px["empty"][i] + px["panel"][i] for i in range(3))
    ptp, pfp, pfn = px["panel"]
    result = json.loads((root / "results" / f"{arm}__test.json").read_text())
    return {
        "arm": arm,
        "tiles": n["empty"] + n["panel"],
        "empty_tiles": n["empty"],
        "iou_bradbury_test": result["by_source"]["bradbury"]["pixel"]["iou"],
        "iou_panel_tiles": ptp / max(ptp + pfp + pfn, 1),
        "iou_all_tiles": tp / max(tp + fp + fn, 1),
        "precision_panel_tiles": ptp / max(ptp + pfp, 1),
        "precision_all_tiles": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "empty_tiles_with_false_panel": alarms,
        "empty_tiles_with_false_panel_share": alarms / max(n["empty"], 1),
        "false_px_on_empty_share": px["empty"][1] / max(fp, 1),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default=ARMS)
    ap.add_argument("--root", type=Path, default=WORK)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    args = ap.parse_args()
    rows = tiles(args.dataset)
    out = [breakdown(a, rows, args.root, args.dataset) for a in args.arms.split(",")]
    res = args.root / "results"
    with open(res / "geotiff_breakdown__test.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    lines = [
        f"Complete Bradbury GeoTIFFs: {out[0]['tiles']:,} tiles, {out[0]['empty_tiles']:,} without a panel.",
        "",
        "| arm | IoU, Bradbury test tiles | IoU, GeoTIFF tiles with a panel | IoU, all GeoTIFF tiles | precision, tiles with a panel | precision, all tiles | recall | empty tiles with a false panel | false-positive pixels on empty tiles |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for o in out:
        lines.append(
            f"| {o['arm']} | {o['iou_bradbury_test']:.3f} | {o['iou_panel_tiles']:.3f} | {o['iou_all_tiles']:.3f} | {o['precision_panel_tiles']:.3f} | "
            f"{o['precision_all_tiles']:.3f} | {o['recall']:.3f} | {o['empty_tiles_with_false_panel']} ({o['empty_tiles_with_false_panel_share']:.1%}) | {o['false_px_on_empty_share']:.0%} |"
        )
    (res / "geotiff_breakdown__test.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
