"""Checks on the built dataset. Skipped when it has not been built."""

import json

import cv2
import numpy as np
import pandas as pd
import pytest

from solar.data import bdappv, bradbury
from solar.eval.select import DATASET
from solar.tiling import plan_tiles, stitch

OUT = DATASET  # $SOLAR512, else solar512/ in the work folder
SUMMARY = json.loads((OUT / "splits/summary.json").read_text()) if (OUT / "splits/summary.json").exists() else {}
FULL = SUMMARY.get("mode") == "full"
pytestmark = pytest.mark.skipif(SUMMARY.get("mode") not in ("full", "sample"), reason="dataset not built")


@pytest.fixture(scope="module")
def manifest():
    return pd.read_csv(OUT / "manifest.csv", dtype={"origin_id": str, "region": str})


@pytest.fixture(scope="module")
def instances():
    return pd.read_csv(OUT / "instances.csv")


def test_no_origin_in_two_splits(manifest):
    m = manifest.assign(
        split=manifest.split.replace("test_full", "test"),
        family=manifest.source.str.replace("_google|_ign", "", regex=True),
    )
    assert (m.groupby(["family", "origin_id"])["split"].nunique() == 1).all()


@pytest.mark.parametrize("split", ["train", "val", "test", "test_full"])
def test_files_match_manifest(manifest, split):
    ids = set(manifest.sample_id[manifest.split == split])
    folders = [f"images/{split}", f"masks/{split}"]
    if split != "test_full":
        folders += [f"yolo_seg/images/{split}", f"yolo_seg/labels/{split}"]
    for folder in folders:
        assert {p.stem for p in (OUT / folder).iterdir()} == ids, folder


def test_random_samples_are_consistent(manifest, instances):
    by_sample = dict(list(instances.groupby("sample_id")))
    for r in manifest.sample(min(1500, len(manifest)), random_state=1).itertuples():
        img = cv2.imread(str(OUT / "images" / r.split / f"{r.sample_id}.png"), cv2.IMREAD_UNCHANGED)
        mask = cv2.imread(str(OUT / "masks" / r.split / f"{r.sample_id}.png"), cv2.IMREAD_UNCHANGED)
        assert img.shape == (512, 512, 3) and img.dtype == np.uint8
        assert mask.shape == (512, 512) and set(np.unique(mask)) <= {0, 255}
        assert np.count_nonzero(mask) == r.panel_pixels and r.has_panel == (r.panel_pixels > 0)
        assert not mask[r.valid_h :].any() and not mask[:, r.valid_w :].any()
        assert not img[r.valid_h :].any() and not img[:, r.valid_w :].any()
        rows = by_sample.get(r.sample_id)
        assert (0 if rows is None else len(rows)) == r.n_instances
        if r.split != "test_full":
            text = (OUT / "yolo_seg/labels" / r.split / f"{r.sample_id}.txt").read_text()
            assert len(text.splitlines()) == (0 if rows is None else rows.in_yolo.sum())


def test_identical_photos_have_identical_masks(manifest):
    scans = [json.loads(p.read_text())["result"] | {"": p.stem.split("-")[0]}
             for p in (OUT / "_state/bdappv_scan").glob("*.json")]
    photos = pd.DataFrame([(f"{bdappv.PREFIX[s['']]}_{i}", *v) for s in scans for i, v in s.items() if i],
                          columns=["sample_id", "md5", "blank"])
    m = manifest.merge(photos, on="sample_id")
    assert len(m) == manifest.source.str.startswith("bdappv").sum()
    assert (m.blank == m.no_imagery).all()
    groups = 0
    for _, g in m[~m.no_imagery].groupby(["source", "split", "md5"]):
        if len(g) > 1:
            masks = {(OUT / "masks" / r.split / f"{r.sample_id}.png").read_bytes() for r in g.itertuples()}
            assert len(masks) == 1, g.sample_id.tolist()
            groups += 1
    assert groups or not FULL
    assert manifest.mask_merged.sum() == SUMMARY["bdappv"]["identical_photo_masks"]["samples_changed"]


@pytest.mark.skipif(not FULL, reason="needs both providers complete")
def test_negative_with_a_positive_counterpart_is_suspect(manifest):
    b = manifest[manifest.source != "bradbury"]
    positive = set(b.origin_id[b.has_panel])
    assert b.suspect_negative[~b.has_panel & b.origin_id.isin(positive)].all()
    assert not b.suspect_negative[b.has_panel].any()


@pytest.mark.skipif(not FULL, reason="needs the full build")
def test_bradbury_is_balanced(manifest):
    b = manifest[(manifest.source == "bradbury") & (manifest.split != "test_full")]
    for _, g in b.groupby("split"):
        assert g.has_panel.sum() == (~g.has_panel).sum()


def test_full_images_stitch_back_to_the_geotiff(manifest):
    full = manifest[manifest.in_test_full]
    assert sorted(full.origin_id.unique()) == SUMMARY["bradbury"]["test_full_images"]
    if FULL:
        assert full.groupby("city")["origin_id"].nunique().to_dict() == {c: 3 for c in bradbury.CITIES}
    for (city, name), g in full.groupby(["city", "origin_id"]):
        source = bradbury.read_image(name, city)
        h, w = source.shape[:2]
        plan = plan_tiles(h, w)
        g = g.sort_values(["tile_row", "tile_col"])
        assert list(zip(g.y0, g.x0)) == [(t.y0, t.x0) for t in plan.tiles]

        def tiles(kind, flag):
            return [cv2.imread(str(OUT / kind / r.split / f"{r.sample_id}.png"), flag) for r in g.itertuples()]

        assert np.array_equal(stitch(tiles("images", cv2.IMREAD_COLOR), plan)[:, :, ::-1], source)
        polys = bradbury.load_polygons()[0].get(name, [])
        assert np.array_equal(stitch(tiles("masks", cv2.IMREAD_UNCHANGED), plan), bradbury.rasterise(polys, h, w))
