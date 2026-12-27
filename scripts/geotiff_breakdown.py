"""Where the errors on the complete Bradbury GeoTIFFs come from: tiles without a panel against tiles with one.

    geotiff_breakdown.py [--arms a,b,c] [--split val] [--reference a[,b]]

Needs the test and test_full predictions and the test results of each arm (evaluate.py --split test).
``--split val`` does the same for 12 complete validation GeoTIFFs: val and val_full predictions (build_bradbury_pool.py), evaluate.py --split val.
``--reference`` adds the difference of every arm to that one (or to each of several), with paired 95% bootstrap intervals over the GeoTIFFs: IoU and number
of empty tiles with a false panel on the complete images, and IoU on the Bradbury tiles of the split. It also adds a table with precision and recall on
those tiles and the IoU of the complete images without the one tile that has the most panel pixels, which can dominate the pooled value.
Writes <root>/results/geotiff_breakdown__<split>.md and .csv, or geotiff_breakdown__<split>__<name>.* with --name.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.eval import contract, metrics  # noqa: E402
from solar.eval.select import DATASET, POOL, WORK  # noqa: E402

ARMS = "yolo26n_seg_jit_onnx_fp32,yolo26n_seg_jit_onnx_int8,segformer_b0_jit_onnx_fp32,segformer_b0_jit_onnx_int8,mirage_ft,mirage_ft_jax"


def read_manifest(folder):
    with open(folder / "manifest.csv", newline="") as f:
        return [r | {"folder": folder} for r in csv.DictReader(f)]


def tiles(dataset, split="test", pool=POOL):
    """Rows of every tile of the complete GeoTIFFs: the test_full split and the test tiles that lie in those images, or the same for val."""
    rows = read_manifest(dataset)
    if split == "test":
        return [r for r in rows if r["split"] == "test_full" or (r["split"] == "test" and r["in_test_full"] == "True")]
    extra = [r for r in read_manifest(pool) if r["split"] == "val_full"]
    whole = {r["origin_id"] for r in extra}
    return extra + [r for r in rows if r["split"] == "val" and r["origin_id"] in whole]


def complete(rows):
    """Stops if a GeoTIFF has missing or repeated tiles."""
    for origin in {r["origin_id"] for r in rows}:
        own = [r for r in rows if r["origin_id"] == origin]
        n = -(-int(own[0]["orig_width"]) // 512) * -(-int(own[0]["orig_height"]) // 512)
        if len({r["sample_id"] for r in own}) != n or len(own) != n:
            sys.exit(f"{origin}: {len(own)} tiles, expected {n}")


def paired(name, one, other, draws=10000, seed=0):
    """95% interval of the IoU difference ``one`` minus ``other`` when GeoTIFFs are drawn with replacement."""
    origins = sorted(other["per_image"])
    a, b = (np.array([o["per_image"][k] for k in origins], float) for o in (one, other))  # tp, fp, fn
    pick = np.random.default_rng(seed).integers(0, len(origins), (draws, len(origins)))
    iou = lambda s: s[..., 0] / s[..., :3].sum(-1)  # noqa: E731
    lo, hi = metrics.interval(iou(a[pick].sum(1)) - iou(b[pick].sum(1)))
    better = int((iou(a) > iou(b)).sum())
    more = np.array([one["alarms_per_image"][k] - other["alarms_per_image"][k] for k in origins], float)
    return {"arm": one["arm"], "minus": name, "iou_diff": float(iou(a.sum(0)) - iou(b.sum(0))), "lo": lo, "hi": hi,
            "geotiffs_better": better, "geotiffs_worse": int((iou(a) < iou(b)).sum()), "geotiffs": len(origins),
            "alarms_diff": int(more.sum()), "alarms_interval": metrics.interval(more[pick].sum(1))}


def bradbury_samples(arm, split, root):
    """Bootstrap samples of the IoU on the Bradbury tiles of the split, paired between arms; GeoTIFFs are drawn, as in compare.py."""
    table = pd.read_csv(root / "results" / f"{arm}__{split}.per_image.csv", dtype={"sample_id": str, "origin_id": str})
    return metrics.bootstrap(table[table["source"] == "bradbury"], draws=10000, cluster="origin_id")["bradbury_iou"]


def breakdown(arm, rows, root, split="test"):
    contract.check_settings(contract.read_arm(arm, root), sorted({r["split"] for r in rows}))
    per_image = {r["origin_id"]: [0, 0, 0] for r in rows}
    px = {"empty": [0, 0, 0], "panel": [0, 0, 0]}  # tp, fp, fn
    n = {"empty": 0, "panel": 0}
    alarms = dict.fromkeys(per_image, 0)
    largest = (0, None)
    for r in rows:
        h, w = int(r["valid_h"]), int(r["valid_w"])
        truth = contract.read_mask(r["folder"] / "masks" / r["split"] / f"{r['sample_id']}.png")[:h, :w]
        pred = contract.read_mask(root / "preds" / arm / r["split"] / f"{r['sample_id']}.png")[:h, :w]
        kind = "panel" if truth.any() else "empty"
        n[kind] += 1
        alarms[r["origin_id"]] += kind == "empty" and bool(pred.any())
        counts = [int(v) for v in ((truth & pred).sum(), (~truth & pred).sum(), (truth & ~pred).sum())]
        largest = max(largest, (int(truth.sum()), counts), key=lambda x: x[0])
        for i, v in enumerate(counts):
            px[kind][i] += v
            per_image[r["origin_id"]][i] += v
    tp, fp, fn = (px["empty"][i] + px["panel"][i] for i in range(3))
    ptp, pfp, pfn = px["panel"]
    result = json.loads((root / "results" / f"{arm}__{split}.json").read_text())
    alarms_per_image, alarms = alarms, sum(alarms.values())
    bradbury, rest = result["by_source"]["bradbury"]["pixel"], [v - w for v, w in zip((tp, fp, fn), largest[1])]
    return {
        "arm": arm,
        "tiles": n["empty"] + n["panel"],
        "empty_tiles": n["empty"],
        f"iou_bradbury_{split}": bradbury["iou"],
        "iou_panel_tiles": ptp / max(ptp + pfp + pfn, 1),
        "iou_all_tiles": tp / max(tp + fp + fn, 1),
        "precision_panel_tiles": ptp / max(ptp + pfp, 1),
        "precision_all_tiles": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "empty_tiles_with_false_panel": alarms,
        "empty_tiles_with_false_panel_share": alarms / max(n["empty"], 1),
        "false_px_on_empty_tiles": px["empty"][1],
        "false_px_on_empty_share": px["empty"][1] / max(fp, 1),
        f"precision_bradbury_{split}": bradbury["precision"],
        f"recall_bradbury_{split}": bradbury["recall"],
        "largest_tile_share_of_panel_px": largest[0] / max(tp + fn, 1),
        "largest_tile_found": largest[1][0] / max(largest[0], 1),
        "iou_without_largest_tile": rest[0] / max(sum(rest), 1),
        "per_image": per_image,
        "alarms_per_image": alarms_per_image,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default=ARMS)
    ap.add_argument("--split", default="test", choices=("test", "val"))
    ap.add_argument("--reference", help="arm for the paired differences, or several, comma separated")
    ap.add_argument("--name", help="added to the file names, so that the table of all arms is kept")
    ap.add_argument("--root", type=Path, default=WORK)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--pool", type=Path, default=POOL)
    args = ap.parse_args()
    rows = tiles(args.dataset, args.split, args.pool)
    complete(rows)
    out = [breakdown(a, rows, args.root, args.split) for a in args.arms.split(",")]
    stem = args.root / "results" / (f"geotiff_breakdown__{args.split}" + (f"__{args.name}" if args.name else ""))
    with open(f"{stem}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[k for k in out[0] if not k.endswith("per_image")], extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    lines = [
        f"Complete Bradbury GeoTIFFs{' (validation)' if args.split == 'val' else ''}: {out[0]['tiles']:,} tiles, {out[0]['empty_tiles']:,} without a panel.",
        "",
        f"| arm | IoU, Bradbury {args.split} tiles | IoU, GeoTIFF tiles with a panel | IoU, all GeoTIFF tiles | precision, tiles with a panel | precision, all tiles | recall | empty tiles with a false panel | false-positive pixels on empty tiles |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for o in out:
        lines.append(
            f"| {o['arm']} | {o[f'iou_bradbury_{args.split}']:.3f} | {o['iou_panel_tiles']:.3f} | {o['iou_all_tiles']:.3f} | {o['precision_panel_tiles']:.3f} | "
            f"{o['precision_all_tiles']:.3f} | {o['recall']:.3f} | {o['empty_tiles_with_false_panel']} ({o['empty_tiles_with_false_panel_share']:.1%}) | {o['false_px_on_empty_share']:.0%} |"
        )
    if args.reference:
        lines += ["", f"Tile with the most panel pixels: {out[0]['largest_tile_share_of_panel_px']:.0%} of all panel pixels of these GeoTIFFs.", "",
                  f"| arm | Bradbury {args.split} tiles: precision | recall | share found of the largest tile | IoU, all GeoTIFF tiles but the largest |", "|---|---|---|---|---|"]
        for o in out:
            lines.append(f"| {o['arm']} | {o[f'precision_bradbury_{args.split}']:.3f} | {o[f'recall_bradbury_{args.split}']:.3f} | "
                         f"{o['largest_tile_found']:.0%} | {o['iou_without_largest_tile']:.3f} |")
        samples = {o["arm"]: bradbury_samples(o["arm"], args.split, args.root) for o in out}
        for name in args.reference.split(","):
            reference = next(o for o in out if o["arm"] == name)
            lines += ["", f"Minus `{name}`, 95% intervals from drawing GeoTIFFs with replacement ({len(reference['per_image'])} complete ones):", "",
                      f"| arm | IoU, all GeoTIFF tiles | GeoTIFFs better / worse | empty tiles with a false panel | IoU, Bradbury {args.split} tiles |", "|---|---|---|---|---|"]
            for o in out:
                if o is not reference:
                    d, key = paired(name, o, reference), f"iou_bradbury_{args.split}"
                    lo, hi = metrics.interval(samples[o["arm"]] - samples[name])
                    lines.append(f"| {d['arm']} | {d['iou_diff']:+.3f} ({d['lo']:+.3f} to {d['hi']:+.3f}) | {d['geotiffs_better']} / {d['geotiffs_worse']} | "
                                 f"{d['alarms_diff']:+d} ({d['alarms_interval'][0]:+.0f} to {d['alarms_interval'][1]:+.0f}) | {o[key] - reference[key]:+.3f} ({lo:+.3f} to {hi:+.3f}) |")
    Path(f"{stem}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
