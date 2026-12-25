"""Mask -> instances -> YOLO polygons."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

MIN_INSTANCE_PX = 4


@dataclass
class Instance:
    idx: int
    bbox: tuple[int, int, int, int]  # x0, y0, x1, y1; x1 and y1 are exclusive
    area_px: int  # panel pixels, holes excluded
    hole_px: int  # background pixels enclosed by the outer contour
    polygon: np.ndarray | None  # (N, 2) x, y pixel centres (i + 0.5); None if degenerate
    pixels: tuple[np.ndarray, np.ndarray]  # ys, xs


def find_instances(mask: np.ndarray, min_px: int = MIN_INSTANCE_PX) -> tuple[list[Instance], int]:
    """8-connected components of a 0/255 mask. Returns (instances, number dropped as tiny)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)
    out: list[Instance] = []
    dropped = 0
    for i in range(1, n):
        x, y, w, h, area = (int(v) for v in stats[i])
        if area < min_px:
            dropped += 1
            continue
        crop = (labels[y : y + h, x : x + w] == i).astype(np.uint8)
        contours, _ = cv2.findContours(crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # An 8-connected component has exactly one outer contour.
        contour = max(contours, key=len)
        filled = cv2.fillPoly(np.zeros_like(crop), [contour], 1)
        pts = contour[:, 0, :].astype(np.float64) + (x + 0.5, y + 0.5)
        ys, xs = np.nonzero(crop)
        out.append(
            Instance(
                idx=len(out),
                bbox=(x, y, x + w, y + h),
                area_px=area,
                hole_px=int(filled.sum()) - area,
                polygon=pts if len(pts) >= 3 else None,
                pixels=(ys + y, xs + x),
            )
        )
    return out, dropped


def yolo_lines(instances: list[Instance], size: int) -> str:
    """Ultralytics segmentation label text, class 0.

    Vertices are pixel centres, so truncating ``coord * size`` to int and filling (what
    Ultralytics does) gives back the instance with holes filled. Ten decimals represent
    every (i + 0.5) / 512 exactly.
    """
    lines = []
    for inst in instances:
        if inst.polygon is not None:
            coords = " ".join(f"{v:.10f}".rstrip("0") for v in (inst.polygon / size).ravel())
            lines.append(f"0 {coords}\n")
    return "".join(lines)
