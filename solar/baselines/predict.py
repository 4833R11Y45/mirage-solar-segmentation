"""Run a predictor over a split and write the prediction contract."""

from __future__ import annotations

import json
import shutil
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from solar.baselines import yolo
from solar.baselines.data import read_rgb
from solar.baselines.runtime import Predictor
from solar.eval import contract
from solar.eval.score import current_truth_hash
from solar.eval.shift import shift_rows, shifted, split_name
from solar.eval.select import POOL, POOL_SPLITS, image_path, load_manifest, select, stitched_rows

GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)  # candidate thresholds


class ThresholdSearch:
    """Pixel F1 on valid pixels for every threshold in GRID, accumulated image by image."""

    def __init__(self):
        self.pos, self.neg = np.zeros(len(GRID) + 1), np.zeros(len(GRID) + 1)

    def add(self, level: np.ndarray, gt: np.ndarray, w: int, h: int) -> None:
        """``level``: number of grid thresholds that are <= the score of the pixel."""
        level, gt = level[:h, :w], gt[:h, :w]
        self.pos += np.bincount(level[gt], minlength=len(self.pos))
        self.neg += np.bincount(level[~gt], minlength=len(self.neg))

    def f1(self) -> np.ndarray:
        tp, fp = (v[::-1].cumsum()[::-1][1:] for v in (self.pos, self.neg))
        return 2 * tp / np.maximum(tp + fp + self.pos.sum(), 1)

    def best(self) -> tuple[float, float]:
        f1 = self.f1()
        i = int(np.argmax(f1))
        return float(GRID[i]), float(f1[i])


def levels(score: np.ndarray) -> np.ndarray:
    return np.searchsorted(GRID, score, side="right").astype(np.uint8)


def pack_raw(kind: str, raw) -> tuple[np.ndarray, list[dict] | None]:
    """Raw output -> (integer map, instances): threshold levels for SegFormer, the instance map for YOLO.
    Lossless for every threshold in GRID, and small as a PNG."""
    return (levels(raw), None) if kind == "segformer" else raw


def local_source(kind: str, weights: Path, dataset: Path, device: str = "cpu", threads: int | None = None, shift: str | None = None):
    """Rows -> (sample_id, integer map, instances, latency in ms), computed in this process."""
    def source(rows):
        predictor = Predictor(kind, weights, device=device, threads=threads)
        predictor.raw(np.zeros((512, 512, 3), np.uint8))  # warm-up
        for r in rows.itertuples(index=False):
            rgb = read_rgb(image_path(dataset, r.split, r.sample_id))
            rgb = np.ascontiguousarray(shifted(rgb, fill=shift)) if shift else rgb
            t0 = time.perf_counter()
            raw = predictor.raw(rgb, GRID[0])
            yield (r.sample_id, *pack_raw(kind, raw), (time.perf_counter() - t0) * 1000)
    return source


def rows_for(split: str, dataset: Path, limit: int | None):
    if split == "test_full":
        rows = stitched_rows(load_manifest(dataset))
        return rows[rows["split"] == "test_full"]
    return select(split, POOL if split in POOL_SPLITS else dataset, limit)


def run(arm: str, kind: str, weights: Path, split: str, dataset: Path, root: Path, device: str = "cpu",
        threads: int | None = None, limit: int | None = None, describe: dict | None = None, source=None, shift: str | None = None) -> dict:
    """On ``val`` the threshold is chosen (best pixel F1) and stored in arm.json; other splits must find it there.

    The threshold is used only with the same weights (by content) and the same val labels it was chosen
    with, and never on a full split if it was chosen on a subset.
    ``shift`` ("mirror" or "flat") predicts the off-centre BDAPPV tiles of solar/eval/shift.py with the threshold chosen on the ordinary val split.
    ``source`` replaces ``local_source`` (modal_predict.py computes the network outputs in the cloud).
    """
    weights = Path(weights).resolve()
    rows = shift_rows(split, dataset, limit) if shift else rows_for(split, dataset, limit)
    tune = split == "val" and not shift
    name = split_name(split, shift) if shift else split
    size, sha = weights.stat().st_size, contract.file_sha256(weights)
    if not tune:
        arm_info = contract.read_arm(arm, root)
        if "score" not in arm_info.get("thresholds", {}):
            raise RuntimeError(f"{arm}: no threshold in arm.json; predict val first")
        if arm_info.get("weights_sha256") != sha:
            raise RuntimeError(f"{arm}: the threshold was chosen for other weights than {weights} has now; predict val again")
        origin = arm_info["thresholds"]["score_chosen_on"]
        if origin["limit"] is not None and limit is None:
            raise RuntimeError(f"{arm}: the threshold was chosen on a subset of {origin['limit']}; predict the full val split first")
        if origin["truth_hash"] != current_truth_hash(select("val", dataset, origin["limit"]), dataset):
            raise RuntimeError(f"{arm}: the val labels changed since the threshold was chosen; predict val again")
        threshold = arm_info["thresholds"]["score"]
    source = source or local_source(kind, weights, POOL if split in POOL_SPLITS else dataset, device, threads, shift)
    writer = contract.Writer(arm, name, root)
    search, temp, pending = ThresholdSearch(), Path(tempfile.mkdtemp(prefix="predict_", dir=root)), {}
    info = {r.sample_id: r for r in rows.itertuples(index=False)}

    def finish(sid, stored, instances, ms, t):
        if kind == "segformer":
            writer.write(sid, stored >= np.searchsorted(GRID, t, side="right"), ms)
        else:
            inst, kept = yolo.filter_instances(stored, instances, t)
            writer.write(sid, inst > 0, ms, inst, kept)

    started = time.time()
    try:
        for sid, stored, instances, ms in source(rows):
            r = info.pop(sid)  # raises on an unknown or repeated sample
            if not tune:
                finish(sid, stored, instances, ms, threshold)
                continue
            gt = contract.read_mask(Path(dataset) / "masks" / split / f"{sid}.png")
            level = stored if kind == "segformer" else levels(np.array([0.0] + [i["score"] for i in instances]))[stored]
            cv2.imwrite(str(temp / f"{sid}.png"), stored, [cv2.IMWRITE_PNG_COMPRESSION, 1])
            search.add(level, gt, int(r.valid_w), int(r.valid_h))
            pending[sid] = (instances, ms)
        if info:
            raise RuntimeError(f"{arm} {split}: no output for {len(info)} images, e.g. {sorted(info)[:3]}")
        if tune:
            threshold, f1 = search.best()
            for sid, (instances, ms) in pending.items():
                finish(sid, cv2.imread(str(temp / f"{sid}.png"), cv2.IMREAD_UNCHANGED), instances, ms, threshold)
            contract.update_arm(
                arm, root, model=kind, weights=str(weights), weights_sha256=sha, file_bytes=size, runtime="onnxruntime CPU" if weights.suffix == ".onnx" else f"pytorch {device}",
                predictor={"factory": "solar.baselines.runtime:make", "kwargs": {"kind": kind, "weights": str(weights), "threshold": threshold}},
                thresholds={"score": threshold, "score_chosen_on": {"limit": limit, "truth_hash": current_truth_hash(rows, dataset)}, "score_chosen": f"max pixel F1 on val ({len(rows)} images): {f1:.4f}"},
                **(describe or {}))
    finally:
        shutil.rmtree(temp)
    writer.close()
    contract.update_arm(arm, root, predictions={name: {"weights_sha256": sha, "score": threshold, "limit": limit}})
    ms = [json.loads(line)["latency_ms"] for line in writer.lines]
    return {"arm": arm, "split": name, "images": len(rows), "threshold": threshold, "seconds": round(time.time() - started, 1),
            "median_latency_ms": round(float(np.median(ms)), 1)}
