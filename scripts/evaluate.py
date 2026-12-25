"""Score one arm from its prediction files (see solar/eval/contract.py).

    evaluate.py --arm X --split val --select-presence   # once: chooses the presence area on val, stores it in arm.json
    evaluate.py --arm X --split test

Writes <root>/results/<arm>__<split>.json and .per_image.csv; for test also the stitched GeoTIFF
check, which needs complete test_full predictions (--no-stitched leaves it out).

The area threshold is stored with hashes of the val masks and val predictions it was chosen on. Scoring
stops if either has changed since, if it was chosen on a subset and the full split is scored, or if a
prediction set was made with other weights or another score threshold than arm.json has now.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.eval import contract, metrics, score  # noqa: E402
from solar.eval.select import DATASET, WORK, truth_hash, load_manifest, select  # noqa: E402

KEY = "presence_min_area_px"
CHOSEN_ON = f"{KEY}_chosen_on"


def val_state(arm: str, manifest, limit: int | None, dataset: Path, root: Path) -> dict:
    rows = select("val", limit=limit, manifest=manifest)
    return {"limit": limit, "images": len(rows), "truth_hash": score.current_truth_hash(rows, dataset),
            "predictions_hash": contract.predictions_hash(arm, "val", rows["sample_id"], root)}


def checked_area(info: dict, args, manifest) -> int:
    """The stored presence threshold, if it still belongs to the current val masks and predictions."""
    thresholds = info.get("thresholds", {})
    if KEY not in thresholds or CHOSEN_ON not in thresholds:
        raise contract.ContractError(f"arm.json has no thresholds.{KEY} with its origin; run --split val --select-presence first")
    then = thresholds[CHOSEN_ON]
    if then["limit"] is not None and args.limit is None:
        raise contract.ContractError(f"{KEY} was chosen on {then['images']} val images; choose it on the full val split")
    now = val_state(args.arm, manifest, then["limit"], args.dataset, args.root)
    changed = [k for k in now if now[k] != then[k]]
    if changed:
        raise contract.ContractError(f"{KEY} is out of date ({', '.join(changed)} of val changed); run --split val --select-presence again")
    return int(thresholds[KEY])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--split", default="test", choices=("val", "test"))
    ap.add_argument("--root", type=Path, default=WORK, help="holds preds/ and results/")
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--limit", type=int, help="score the fixed stratified subset of this size (smoke tests)")
    ap.add_argument("--select-presence", action="store_true", help="choose the image-level area threshold (val only)")
    ap.add_argument("--draws", type=int, default=1000)
    ap.add_argument("--no-stitched", action="store_true", help="test only: leave out the complete GeoTIFFs")
    args = ap.parse_args()
    if args.select_presence and args.split != "val":
        ap.error("--select-presence is allowed on val only")
    try:
        evaluate(args)
    except contract.ContractError as e:
        sys.exit(f"error: {e}")


def evaluate(args) -> None:
    stitched = args.split == "test" and args.limit is None and not args.no_stitched
    manifest = load_manifest(args.dataset)
    rows = select(args.split, limit=args.limit, manifest=manifest)
    arm = contract.read_arm(args.arm, args.root)
    record = contract.check_settings(arm, ["val", args.split] + ["test_full"] * stitched)
    if not args.select_presence:
        area = checked_area(arm, args, manifest)
    df = score.score_split(rows, args.arm, args.split, args.dataset, args.root)
    if args.select_presence:
        area, f1 = metrics.best_min_area(df)
        arm = contract.update_arm(args.arm, args.root, thresholds={
            KEY: area, CHOSEN_ON: val_state(args.arm, manifest, args.limit, args.dataset, args.root),
            f"{KEY}_chosen": f"max image-level F1 on val ({len(df)} images): {f1:.4f}"})

    share = df[df["source"] == "bradbury"]["gt_px"].gt(0).mean()
    boot = {"images": metrics.bootstrap(df, args.draws), "origins": metrics.bootstrap(df, args.draws, cluster="origin_id")}
    result = {
        "arm": args.arm, "split": args.split, "n_images": len(df), "subset": args.limit is not None,
        "truth_hash": truth_hash(df), KEY: area,
        "prediction_settings": record, "weights_sha256": arm.get("weights_sha256"),
        "instances_from": "instance maps" if df["own_instances"].any() else "connected components",
        "images_where_instances_differ_from_mask": int(df["inst_differs_from_mask"].sum()),
        "bradbury_positive_tile_share": None if np.isnan(share) else float(share),
        **metrics.summarise(df, area),
        "ci95": {k: {m: metrics.interval(v) for m, v in b.items()} for k, b in boot.items()},
        "latency_ms_from_meta": {"median": float(np.nanmedian(df["latency_ms"].astype(float))),
                                 "p90": float(np.nanpercentile(df["latency_ms"].astype(float), 90))},
    }
    out = args.root / "results"
    out.mkdir(parents=True, exist_ok=True)
    if args.split == "test":
        result["stitched"] = None  # not scored: --no-stitched or a subset
    if stitched:
        result["stitched"] = score.score_stitched(manifest, args.arm, args.dataset, args.root, out / "stitched" / args.arm, area)
    df.to_csv(out / f"{args.arm}__{args.split}.per_image.csv", index=False)
    contract.write_json(out / f"{args.arm}__{args.split}.json", result)
    print(json.dumps({k: result[k]["pixel"] for k in ("micro", "macro")}
                     | {"presence": result["micro"]["presence"], "instance_f1": result["micro"]["instance"]["f1"],
                        "ci95_micro_iou": result["ci95"]["images"]["micro_iou"],
                        "stitched_iou": (result.get("stitched") or {}).get("overall", {}).get("iou")}, indent=1))


if __name__ == "__main__":
    main()
