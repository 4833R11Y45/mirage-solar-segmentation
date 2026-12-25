"""Bradbury (California ortho tiles with solar array polygons) -> 512 px samples.

Pixel coordinates in ``polygonVertices_PixelCoordinates.csv``: the columns named
``lon*`` are x (columns, rightwards) and ``lat*`` are y (rows, downwards) from the top-left,
1-based: array index = annotation - 1. ``scripts/check_bradbury_alignment.py`` measures this.
"""

from __future__ import annotations

import csv
import io
import random
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import tifffile
from skimage.draw import polygon as fill_polygon

from solar.data.common import SEED, write_sample
from solar.eval.select import RAW
from solar.tiling import extract_tile, plan_tiles

ROOT = RAW / "Bradbury"
ANNOTATIONS = ROOT / "annotations"
CITIES = ("Fresno", "Modesto", "Oxnard", "Stockton")
FRACTIONS = {"train": 0.70, "val": 0.15, "test": 0.15}
TEST_FULL_PER_CITY = 3
# Annotation coordinate of the centre of the top-left pixel (1-based, MATLAB style).
PIXEL_CENTRE = 1.0


@dataclass(frozen=True)
class Poly:
    polygon_id: int
    xy: np.ndarray  # (N, 2) x, y in annotation coordinates


@lru_cache(maxsize=1)
def load_polygons() -> tuple[dict[str, list[Poly]], list[dict]]:
    """Polygons per image name, plus annotation rows that have no vertices."""
    vertices = {}
    with open(ANNOTATIONS / "polygonVertices_PixelCoordinates.csv", newline="") as f:
        reader = csv.reader(f)
        next(reader)
        for r in reader:
            # Open rings are padded with empty/NaN cells after the last vertex.
            v = np.array([float(x) for x in r[2:] if x not in ("", "NaN", "nan")])
            vertices[int(r[0])] = v.reshape(-1, 2)
    per_image: dict[str, list[Poly]] = defaultdict(list)
    missing = []
    with open(ANNOTATIONS / "polygonDataExceptVertices.csv", newline="") as f:
        for r in csv.DictReader(f):
            pid = int(r["polygon_id"])
            if pid in vertices:
                per_image[r["image_name"]].append(Poly(pid, vertices[pid]))
            else:
                missing.append({"polygon_id": pid, "image_name": r["image_name"], "city": r["city"]})
    return dict(per_image), missing


def list_images() -> dict[str, str]:
    """image name -> city, for every GeoTIFF on disk."""
    return {p.stem: city for city in CITIES for p in sorted((ROOT / city).glob("*.tif"))}


def read_image(name: str, city: str) -> np.ndarray:
    # Read in small pieces: one 75 MB read from a WSL-mounted Windows drive can fail with ENOMEM.
    path = ROOT / city / f"{name}.tif"
    data = bytearray(path.stat().st_size)
    view = memoryview(data)
    done = 0
    with open(path, "rb", buffering=0) as f:
        while n := f.readinto(view[done : done + (1 << 20)]):
            done += n
    if done != len(data):
        raise OSError(f"{path}: read {done} of {len(data)} bytes")
    # Closing the buffer matters: tifffile objects sit in reference cycles and would keep it alive.
    with io.BytesIO(data) as buffer, tifffile.TiffFile(buffer) as tif:
        img = tif.pages[0].asarray()
    if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] not in (3, 4):
        raise ValueError(f"{name}: unexpected array {img.shape} {img.dtype}")
    return img[:, :, :3]


def polygon_pixels(poly: Poly, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """Pixels whose centre lies inside the polygon, clipped to the image."""
    return fill_polygon(poly.xy[:, 1] - PIXEL_CENTRE, poly.xy[:, 0] - PIXEL_CENTRE, (height, width))


def rasterise(polys: list[Poly], height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), np.uint8)
    for p in polys:
        mask[polygon_pixels(p, height, width)] = 255
    return mask


def scan_image(name: str, city: str) -> dict:
    """Per-tile panel pixels and blank (single-colour) tiles of one GeoTIFF."""
    img = read_image(name, city)
    height, width = img.shape[:2]
    polys = load_polygons()[0].get(name, [])
    mask = rasterise(polys, height, width)
    plan = plan_tiles(height, width)
    panel, blank = [], []
    for t in plan.tiles:
        window = np.s_[t.y0 : t.y0 + t.valid_h, t.x0 : t.x0 + t.valid_w]
        panel.append(int(np.count_nonzero(mask[window])))
        blank.append(bool(np.ptp(img[window].reshape(-1, 3), axis=0).max() == 0))
    lost = [p.polygon_id for p in polys if len(polygon_pixels(p, height, width)[0]) == 0]
    black = float((img.max(axis=2) == 0).mean())
    return {
        "name": name, "city": city, "height": height, "width": width, "n_polygons": len(polys),
        "panel": panel, "blank": blank, "polygons_without_pixels": lost, "black_fraction": black,
    }


def split_images(scans: dict[str, dict], seed: int = SEED) -> dict[str, str]:
    """Whole-GeoTIFF split, stratified by city and by whether the image has polygons."""
    strata = defaultdict(list)
    for name in sorted(scans):
        strata[scans[name]["city"], scans[name]["n_polygons"] > 0].append(name)
    out = {}
    for key in sorted(strata):
        names = strata[key]
        random.Random(f"split-{seed}-{key[0]}-{key[1]}").shuffle(names)
        n_val = round(len(names) * FRACTIONS["val"])
        n_test = round(len(names) * FRACTIONS["test"])
        for i, name in enumerate(names):
            out[name] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return out


def select_tiles(scans: dict[str, dict], splits: dict[str, str], seed: int = SEED):
    """Choose tiles. Returns ({image: {tile index: split}}, sorted test_full image names)."""
    chosen: dict[str, dict[int, str]] = defaultdict(dict)
    for split in FRACTIONS:
        names = [n for n in sorted(scans) if splits[n] == split]
        pos = [(n, i) for n in names for i, px in enumerate(scans[n]["panel"]) if px > 0]
        neg = [
            (n, i)
            for n in names
            for i, px in enumerate(scans[n]["panel"])
            if px == 0 and not scans[n]["blank"][i]
        ]
        if len(neg) < len(pos):
            raise ValueError(f"{split}: only {len(neg)} empty tiles for {len(pos)} positives")
        for n, i in pos + random.Random(f"empty-{seed}-{split}").sample(neg, len(pos)):
            chosen[n][i] = split
    full = []
    for city in CITIES:
        names = [n for n in sorted(scans) if splits[n] == "test" and scans[n]["city"] == city]
        random.Random(f"full-{seed}-{city}").shuffle(names)
        names.sort(key=lambda n: scans[n]["n_polygons"] == 0)  # stable: images with panels first
        full += names[:TEST_FULL_PER_CITY]
    for n in full:
        for i in range(len(scans[n]["panel"])):
            chosen[n].setdefault(i, "test_full")
    return {n: dict(sorted(chosen[n].items())) for n in sorted(chosen)}, sorted(full)


def build_image(name: str, city: str, tiles: dict[int, str], in_full: bool, out: Path | None) -> dict:
    """Write the chosen tiles of one GeoTIFF."""
    img = read_image(name, city)
    height, width = img.shape[:2]
    polys = load_polygons()[0].get(name, [])
    mask = rasterise(polys, height, width)
    plan = plan_tiles(height, width)
    owners = defaultdict(list)  # tile index -> [(polygon id, ys, xs) in tile coordinates]
    for p in polys:
        ys, xs = polygon_pixels(p, height, width)
        index = (ys // plan.tile) * plan.cols + xs // plan.tile
        for i in np.unique(index):
            keep = index == i
            owners[int(i)].append((p.polygon_id, ys[keep] % plan.tile, xs[keep] % plan.tile))

    records = []
    for i, split in tiles.items():
        t = plan.tiles[i]
        tile_mask = extract_tile(mask, plan, t)

        def polygon_ids(inst, tile_owners=owners[i]):
            comp = np.zeros((plan.tile, plan.tile), bool)
            comp[inst.pixels] = True
            return sorted(pid for pid, ys, xs in tile_owners if comp[ys, xs].any())

        row = {
            "sample_id": f"brb_{name}_r{t.row:02d}_c{t.col:02d}", "split": split, "source": "bradbury",
            "origin_id": name, "city": city, "region": "California", "in_test_full": in_full,
            "tile_row": t.row, "tile_col": t.col, "x0": t.x0, "y0": t.y0,
            "orig_width": width, "orig_height": height, "valid_w": t.valid_w, "valid_h": t.valid_h,
        }
        records.append(write_sample(out, row, extract_tile(img, plan, t), tile_mask, polygon_ids))
    return {"records": records}
