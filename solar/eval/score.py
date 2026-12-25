"""Score one arm on one split from its prediction files."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from solar.eval import contract, metrics
from solar.eval.contract import ContractError
from solar.eval.select import image_path, mask_sha, stitched_rows, truth_hash
from solar.tiling import plan_tiles, stitch


def score_split(rows: pd.DataFrame, arm: str, split: str, dataset: Path, root: Path, workers: int = 4) -> pd.DataFrame:
    """One record per row of ``rows``. A sample without a prediction is an error."""
    meta = contract.read_meta(arm, split, root)
    missing = sorted(set(rows["sample_id"]) - set(meta))
    if missing:
        raise ContractError(f"{arm}/{split}: {len(missing)} of {len(rows)} samples have no meta line, e.g. {missing[:3]}")
    directory = contract.arm_dir(arm, root) / split

    def one(row) -> dict:
        gt = contract.read_mask(Path(dataset) / "masks" / split / f"{row.sample_id}.png")
        pred, inst = contract.read_prediction(directory, row.sample_id, meta[row.sample_id])
        rec = metrics.image_record(gt, pred, inst, int(row.valid_w), int(row.valid_h))
        return {"sample_id": row.sample_id, "source": row.source, "origin_id": row.origin_id,
                "latency_ms": meta[row.sample_id].get("latency_ms"), "own_instances": inst is not None,
                "gt_sha": mask_sha(gt, int(row.valid_w), int(row.valid_h))} | rec

    with ThreadPoolExecutor(workers) as pool:
        return pd.DataFrame(list(pool.map(one, rows.itertuples(index=False))))


def current_truth_hash(rows: pd.DataFrame, dataset: Path, workers: int = 4) -> str:
    """``truth_hash`` of the masks on disk now, without scoring anything."""
    def one(row):
        return mask_sha(contract.read_mask(Path(dataset) / "masks" / row.split / f"{row.sample_id}.png"), int(row.valid_w), int(row.valid_h))

    with ThreadPoolExecutor(workers) as pool:
        return truth_hash(rows.assign(gt_sha=list(pool.map(one, rows.itertuples(index=False)))))


def score_stitched(manifest: pd.DataFrame, arm: str, dataset: Path, root: Path, out: Path, min_area: int,
                   view: int = 1200) -> dict:
    """Stitch the tiles of each fully tiled test GeoTIFF and score the whole image.

    These images contain every tile, so panels are as rare as in reality. The Bradbury part of
    ``test`` is half positive tiles by construction, which flatters precision and IoU.
    Masks are only cut and pasted here, never resized. An incomplete prediction set is an error. Writes image | GT | prediction PNGs.
    """
    rows = stitched_rows(manifest)
    if rows.empty:
        raise ContractError("the dataset has no completely tiled GeoTIFFs")
    meta = {s: contract.read_meta(arm, s, root) for s in sorted(set(rows["split"]))}
    out.mkdir(parents=True, exist_ok=True)
    images, tiles = {}, []
    for origin, g in rows.groupby("origin_id"):
        plan = plan_tiles(int(g["orig_height"].iloc[0]), int(g["orig_width"].iloc[0]))
        if [(t.row, t.col) for t in plan.tiles] != [(int(r), int(c)) for r, c in zip(g["tile_row"], g["tile_col"])]:
            raise ContractError(f"{origin}: manifest tiles do not cover the image")
        gone = [s for s, p in zip(g["sample_id"], g["split"]) if s not in meta[p]]
        if gone:
            raise ContractError(f"{arm}: {origin} has {len(gone)} tiles without a prediction, e.g. {gone[:3]}")
        pairs = list(zip(g["split"], g["sample_id"]))
        gt = stitch([contract.read_mask(Path(dataset) / "masks" / s / f"{i}.png") for s, i in pairs], plan)
        pred = stitch([contract.read_mask(contract.arm_dir(arm, root) / s / f"{i}.png") for s, i in pairs], plan)
        tiles += [{"gt_px": int(gt[y : y + t.valid_h, x : x + t.valid_w].sum()), "pred_px": int(pred[y : y + t.valid_h, x : x + t.valid_w].sum())}
                  for t in plan.tiles for y, x in [(t.y0, t.x0)]]
        rgb = stitch([cv2.imread(str(image_path(dataset, s, i))) for s, i in pairs], plan)
        tp, fp, fn = (int(v.sum()) for v in (gt & pred, ~gt & pred, gt & ~pred))
        images[origin] = {"height": plan.height, "width": plan.width, "tiles": len(plan), "tp": tp, "fp": fp, "fn": fn,
                          **metrics.pixel_metrics({"tp": tp, "fp": fp, "fn": fn})}
        cv2.imwrite(str(out / f"{origin}.png"), side_by_side(rgb, gt, pred, view))
    total = {k: sum(v[k] for v in images.values()) for k in ("tp", "fp", "fn")}
    tiles = pd.DataFrame(tiles)
    return {"truth_hash": current_truth_hash(rows, dataset), "prevalence": "realistic: every tile of the images is scored", "n_geotiffs": len(images), "n_tiles": len(tiles),
            "positive_tile_share": float((tiles["gt_px"] > 0).mean()), "overall": total | metrics.pixel_metrics(total),
            "tile_presence": metrics.presence_metrics(tiles, min_area), "per_geotiff": images}


def side_by_side(bgr: np.ndarray, gt: np.ndarray, pred: np.ndarray, view: int) -> np.ndarray:
    """image | GT | prediction, each at most ``view`` px high. Masks are max-pooled so tiny panels stay visible."""
    h, w = gt.shape
    f = max(1, -(-max(h, w) // view))
    hh, ww = -(-h // f), -(-w // f)

    def pool(m):
        padded = np.zeros((hh * f, ww * f), bool)
        padded[:h, :w] = m
        small = padded.reshape(hh, f, ww, f).any((1, 3))
        return np.repeat((small * 255).astype(np.uint8)[:, :, None], 3, 2)

    gap = np.full((hh, 8, 3), 128, np.uint8)
    return np.concatenate([cv2.resize(bgr, (ww, hh), interpolation=cv2.INTER_AREA), gap, pool(gt), gap, pool(pred)], 1)
