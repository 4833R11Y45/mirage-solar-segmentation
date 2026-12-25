"""Paths, record formats and atomic writes shared by the dataset builders."""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

from solar.data.labels import find_instances, yolo_lines
from solar.tiling import TILE

SEED = 0
SPLITS = ("train", "val", "test", "test_full")
PROJECT = Path(__file__).resolve().parents[2]

MANIFEST_COLUMNS = [
    "sample_id", "split", "source", "origin_id", "city", "region", "has_panel", "panel_pixels",
    "n_instances", "n_tiny_dropped", "suspect_negative", "no_imagery", "in_test_full", "tile_row", "tile_col", "x0", "y0",
    "orig_width", "orig_height", "valid_w", "valid_h",
]
INSTANCE_COLUMNS = [
    "sample_id", "instance_idx", "x0", "y0", "x1", "y1", "area_px", "hole_px", "in_yolo", "polygon_ids",
]


def write_atomic(path: Path, data: bytes | str) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    if isinstance(data, str):
        data = data.encode()
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, json.dumps(obj, indent=1, sort_keys=True) + "\n")


def write_png(path: Path, array: np.ndarray) -> None:
    """Write RGB or single-channel uint8."""
    if array.ndim == 3:
        array = array[:, :, ::-1]
    ok, buf = cv2.imencode(".png", array, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not ok:
        raise RuntimeError(f"PNG encoding failed for {path}")
    write_atomic(path, buf.tobytes())


def make_dirs(out: Path) -> None:
    for split in SPLITS:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "masks" / split).mkdir(parents=True, exist_ok=True)
        if split != "test_full":
            (out / "yolo_seg" / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "yolo_seg" / "labels" / split).mkdir(parents=True, exist_ok=True)
    for name in ("splits", "qa", "_state"):
        (out / name).mkdir(parents=True, exist_ok=True)


def write_sample(out: Path | None, row: dict, image: np.ndarray, mask: np.ndarray, polygon_ids=None) -> dict:
    """Write image, mask and YOLO label; return {"manifest": row, "instances": rows}.

    ``polygon_ids(instance)`` may supply the source polygon ids of an instance.
    With ``out=None`` (dry run) the records are computed but no file is written.
    """
    if image.shape != (TILE, TILE, 3) or image.dtype != np.uint8:
        raise ValueError(f"{row['sample_id']}: bad image {image.shape} {image.dtype}")
    if mask.shape != (TILE, TILE) or not np.isin(mask, (0, 255)).all():
        raise ValueError(f"{row['sample_id']}: bad mask {mask.shape}")
    split, sid = row["split"], row["sample_id"]
    instances, dropped = find_instances(mask)
    panel = int(np.count_nonzero(mask))
    if out is not None:
        write_png(out / "images" / split / f"{sid}.png", image)
        write_png(out / "masks" / split / f"{sid}.png", mask)
        if split != "test_full":
            link = out / "yolo_seg" / "images" / split / f"{sid}.png"
            if not link.is_symlink():
                link.symlink_to(f"../../../images/{split}/{sid}.png")
            write_atomic(out / "yolo_seg" / "labels" / split / f"{sid}.txt", yolo_lines(instances, TILE))
    row = row | {
        "has_panel": panel > 0, "panel_pixels": panel, "n_instances": len(instances), "n_tiny_dropped": dropped,
    }
    rows = [
        {
            "sample_id": sid, "instance_idx": i.idx,
            "x0": i.bbox[0], "y0": i.bbox[1], "x1": i.bbox[2], "y1": i.bbox[3],
            "area_px": i.area_px, "hole_px": i.hole_px, "in_yolo": i.polygon is not None,
            "polygon_ids": ";".join(map(str, polygon_ids(i))) if polygon_ids else "",
        }
        for i in instances
    ]
    return {"manifest": row, "instances": rows}
