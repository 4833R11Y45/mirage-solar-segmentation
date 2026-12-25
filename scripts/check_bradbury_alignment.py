"""Measure how Bradbury annotation coordinates map to pixels.

1. Axis order: panels differ from the ground just outside them, so the colour contrast
   between a polygon's inside and a ring around it is far higher for the right
   interpretation (x,y as stored) than for swapped or flipped ones.
2. Origin: shift polygons by sub-pixel amounts and find the shift that maximises the
   mean image gradient along the outlines, averaged over many polygons.
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import map_coordinates

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.data.bradbury import list_images, load_polygons, read_image  # noqa: E402

SHIFTS = np.arange(-4, 4.01, 0.5)


def outline(xy: np.ndarray) -> np.ndarray:
    pts = np.vstack([xy, xy[:1]])
    seg = [a + (b - a) * np.linspace(0, 1, max(2, int(np.hypot(*(b - a)))))[:, None] for a, b in zip(pts, pts[1:])]
    return np.vstack(seg)


def contrast(gray: np.ndarray, xy: np.ndarray) -> float | None:
    h, w = gray.shape
    x0, y0 = np.floor(xy.min(0)).astype(int) - 8
    x1, y1 = np.ceil(xy.max(0)).astype(int) + 8
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.rint(xy - (x0, y0)).astype(np.int32)], 1)
    ring = cv2.dilate(m, np.ones((9, 9), np.uint8)) - cv2.dilate(m, np.ones((3, 3), np.uint8))
    g = gray[y0:y1, x0:x1]
    inner = cv2.erode(m, np.ones((3, 3), np.uint8))
    if not inner.any() or not ring.any():
        return None
    return float(g[ring > 0].mean() - g[inner > 0].mean())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images-per-city", type=int, default=6)
    args = ap.parse_args()
    polys, _ = load_polygons()
    by_city = defaultdict(list)
    for name, city in sorted(list_images().items()):
        if name in polys:
            by_city[city].append(name)
    total = np.zeros((len(SHIFTS), len(SHIFTS)))
    for city, names in by_city.items():
        random.Random(0).shuffle(names)
        scores = defaultdict(list)
        grid = np.zeros_like(total)
        n = 0
        for name in names[: args.images_per_city]:
            gray = cv2.cvtColor(read_image(name, city), cv2.COLOR_RGB2GRAY).astype(np.float32)
            h, w = gray.shape
            grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
            for p in polys[name]:
                xy = p.xy
                variants = {
                    "x,y": xy, "swapped": xy[:, ::-1],
                    "y flipped": np.c_[xy[:, 0], h - xy[:, 1]], "x flipped": np.c_[w - xy[:, 0], xy[:, 1]],
                }
                for k, v in variants.items():
                    c = contrast(gray, v)
                    if c is not None:
                        scores[k].append(c)
                pts = outline(xy)
                if pts.min() < 6 or pts[:, 0].max() > w - 7 or pts[:, 1].max() > h - 7:
                    continue
                n += 1
                for i, dy in enumerate(SHIFTS):
                    for j, dx in enumerate(SHIFTS):
                        # Index coordinates: pixel i has its centre at i.
                        grid[i, j] += map_coordinates(grad, (pts[:, 1] + dy, pts[:, 0] + dx), order=1).mean()
        total += grid
        print(f"{city}: {n} polygons; median(ring - inside) brightness:",
              {k: round(float(np.median(v)), 1) for k, v in scores.items()})
        report(grid / max(n, 1))
    print("all cities:")
    report(total)


def report(grid: np.ndarray) -> None:
    """Peak of the shift surface, refined with a parabola in each axis."""
    i, j = np.unravel_index(grid.argmax(), grid.shape)

    def refine(line, k):
        if not 0 < k < len(line) - 1:
            return SHIFTS[k]
        a, b, c = line[k - 1 : k + 2]
        return SHIFTS[k] + 0.5 * (a - c) / (a - 2 * b + c) * (SHIFTS[1] - SHIFTS[0])

    print(f"  gradient peak: index = annotation + ({refine(grid[i], j):+.2f} x, {refine(grid[:, j], i):+.2f} y)")


if __name__ == "__main__":
    main()
