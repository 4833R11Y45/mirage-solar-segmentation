"""The built dataset checked with a second implementation of labelling, rasterising and reading (no code of solar/data).

Needs the built dataset and the Bradbury files; skipped without them. By default 2,000 random samples are read; set
ACCEPTANCE_FULL=1 to read all, which also enables the search for identical images across splits.
"""

import csv
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd
import pytest
import tifffile
from scipy import ndimage

from solar.eval.select import DATASET, RAW

FULL = os.environ.get("ACCEPTANCE_FULL") == "1"
ANNOTATIONS = RAW / "Bradbury" / "annotations"
pytestmark = pytest.mark.skipif(not (DATASET / "instances.csv").exists(), reason="dataset not built")


@pytest.fixture(scope="module")
def manifest():
    return pd.read_csv(DATASET / "manifest.csv", dtype={"origin_id": str, "region": str})


def read(kind, r, flag=cv2.IMREAD_UNCHANGED):
    return cv2.imread(str(DATASET / kind / r.split / f"{r.sample_id}.png"), flag)


def test_instances_and_labels(manifest):
    table = pd.read_csv(DATASET / "instances.csv")
    boxes = {k: sorted(map(tuple, g[["x0", "y0", "x1", "y1", "area_px"]].to_numpy().tolist())) for k, g in table.groupby("sample_id")}
    in_yolo = table.groupby("sample_id").in_yolo.sum().to_dict()

    def check(r):
        mask = read("masks", r) > 0
        labels, _ = ndimage.label(mask, structure=np.ones((3, 3)))
        found = [(s[1].start, s[0].start, s[1].stop, s[0].stop, int((labels[s] == i).sum())) for i, s in enumerate(ndimage.find_objects(labels), 1)]
        large = sorted(b for b in found if b[4] >= 4)
        ok = large == boxes.get(r.sample_id, []) and len(large) == r.n_instances and len(found) - len(large) == r.n_tiny_dropped
        if r.split != "test_full":
            lines = (DATASET / "yolo_seg/labels" / r.split / f"{r.sample_id}.txt").read_text().splitlines()
            ok &= len(lines) == in_yolo.get(r.sample_id, 0)
            for line in lines:
                name, *xy = line.split()
                xy = np.array(xy, float)
                ok &= name == "0" and len(xy) >= 6 and len(xy) % 2 == 0 and xy.min() >= 0 and xy.max() <= 1
        return None if ok else r.sample_id

    rows = manifest if FULL else manifest.sample(min(2000, len(manifest)), random_state=3)
    with ThreadPoolExecutor(8) as pool:
        assert [x for x in pool.map(check, rows.itertuples()) if x] == []


def polygons():
    with (ANNOTATIONS / "polygonDataExceptVertices.csv").open() as f:
        image = {int(r["polygon_id"]): r["image_name"] for r in csv.DictReader(f)}
    out = {}
    with (ANNOTATIONS / "polygonVertices_PixelCoordinates.csv").open() as f:
        for r in list(csv.reader(f))[1:]:
            xy = [float(x) for x in r[2:] if x.strip() not in ("", "NaN", "nan")]
            if int(r[0]) in image:
                out.setdefault(image[int(r[0])], []).append(np.array(xy[: len(xy) // 2 * 2]).reshape(-1, 2) - 1.0)
    return out


def raster(shapes, h, w):
    """Even-odd rule at pixel centres."""
    m = np.zeros((h, w), bool)
    for xy in shapes:
        x0, y0 = np.maximum(np.floor(xy.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(xy.max(0)).astype(int) + 1, (w, h))
        if x1 <= x0 or y1 <= y0:
            continue
        x, y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        inside = np.zeros(x.shape, bool)
        for (ax, ay), (bx, by) in zip(xy, np.roll(xy, -1, 0)):
            if ay != by:
                inside ^= ((ay > y) != (by > y)) & (x < (bx - ax) * (y - ay) / (by - ay) + ax)
        m[y0:y1, x0:x1] |= inside
    return m


@pytest.mark.skipif(not ANNOTATIONS.exists(), reason="Bradbury files not present")
def test_bradbury_tiles_and_masks(manifest):
    """One complete GeoTIFF per city: tiles equal the source pixels, masks equal another rasteriser up to polygon edges."""
    shapes = polygons()
    full = manifest[manifest.in_test_full]
    for city, g in full.groupby("city"):
        name = next(n for n in sorted(g.origin_id.unique()) if n in shapes)
        image = tifffile.imread(RAW / "Bradbury" / city / f"{name}.tif")[..., :3]
        mask = raster(shapes[name], *image.shape[:2])
        same = union = 0
        for r in g[g.origin_id == name].itertuples():
            y, x, h, w = int(r.y0), int(r.x0), int(r.valid_h), int(r.valid_w)
            assert np.array_equal(read("images", r, cv2.IMREAD_COLOR)[:h, :w, ::-1], image[y : y + h, x : x + w]), r.sample_id
            a, b = read("masks", r)[:h, :w] > 0, mask[y : y + h, x : x + w]
            same, union = same + int((a & b).sum()), union + int((a | b).sum())
        assert same / union > 0.99, (city, name)


@pytest.mark.skipif(not FULL, reason="reads every image; set ACCEPTANCE_FULL=1")
def test_no_identical_images_across_splits(manifest):
    rows = manifest[~manifest.no_imagery.astype(bool)]

    def key(r):
        image = read("images", r)
        return hashlib.sha1(image.tobytes()).hexdigest() if image.std() > 3 else None

    with ThreadPoolExecutor(8) as pool:
        rows = rows.assign(key=list(pool.map(key, rows.itertuples())), group=rows.split.replace("test_full", "test")).dropna(subset=["key"])
    spread = rows.groupby("key").group.nunique()
    assert spread[spread > 1].index.tolist() == []
