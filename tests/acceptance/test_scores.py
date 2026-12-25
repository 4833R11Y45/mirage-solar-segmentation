"""Made-up predictions on real ground truth, scored by scripts/evaluate.py and by the independent reference.py.

Needs the built dataset; skipped without it. Takes a few minutes.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
import reference as ref

from solar.eval.select import DATASET, REPO

SOURCES = ["bdappv_google", "bdappv_ign", "bradbury"]
ARMS = ["perfect", "empty", "shift5", "delete1", "noise", "perfectpad", "instmap", "tilecode"]
pytestmark = pytest.mark.skipif(not (DATASET / "manifest.csv").exists(), reason="dataset not built")


def flagged(m):
    return m.suspect_negative.astype(bool) | m.no_imagery.astype(bool)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """150 tiles per source in val and test, edge tiles, some excluded rows, and the 12 complete GeoTIFFs."""
    folder = tmp_path_factory.mktemp("acceptance")
    data = folder / "data"
    data.mkdir()
    for k in ("images", "masks"):
        os.symlink(DATASET / k, data / k)
    m = pd.read_csv(DATASET / "manifest.csv", dtype={"sample_id": str, "origin_id": str, "region": str})
    keep = [m[(m.split == "test_full") | m.in_test_full]]
    for split in ("val", "test"):
        rows = m[(m.split == split) & ~m.in_test_full]
        for s in SOURCES:
            for positive in (True, False):
                g = rows[(rows.source == s) & ~flagged(rows) & (rows.has_panel == positive)]
                keep.append(g.sample(min(75, len(g)), random_state=1))
        edge = rows[(rows.source == "bradbury") & ((rows.valid_w < 512) | (rows.valid_h < 512))]
        bad = rows[flagged(rows)]
        keep += [edge.sample(min(60, len(edge)), random_state=5), bad.sample(min(60, len(bad)), random_state=7)]
    m = pd.concat(keep).drop_duplicates("sample_id")
    m.to_csv(data / "manifest.csv", index=False)
    return folder, m


def truth(r):
    return cv2.imread(str(DATASET / "masks" / r.split / f"{r.sample_id}.png"), 0) > 0


def predict(arm, gt, r, rng):
    """(mask, instance map or None)"""
    pad = np.zeros((512, 512), bool)
    pad[int(r.valid_h):] = True
    pad[:, int(r.valid_w):] = True
    if arm == "empty":
        return np.zeros_like(gt), None
    if arm == "shift5":
        p = np.zeros_like(gt)
        p[:, 5:] = gt[:, :-5]
        return p, None
    if arm == "delete1":
        labels, p = ref.lab(gt), gt.copy()
        if labels.max():
            p[labels == rng.integers(1, labels.max() + 1)] = False
        return p, None
    if arm == "noise":
        p = gt ^ cv2.resize((rng.random((64, 64)) < 0.04).astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST).astype(bool)
        p[rng.integers(0, 512, 30), rng.integers(0, 512, 30)] = True
        return p, None
    if arm == "perfectpad":
        return gt | pad, None
    if arm == "instmap":  # shuffled ids, half of the first instances split in two, junk in the padding
        labels = ref.lab(gt)
        inst = np.r_[0, rng.permutation(labels.max()) * 7 + 3][labels].astype(np.uint16)
        if labels.max() and rng.random() < 0.5:
            box = ndimage.find_objects(labels)[0]
            right = labels == 1
            right[:, : (box[1].start + box[1].stop) // 2] = False
            inst[right] = 60000
        inst[pad] = 61000
        return inst > 0, inst
    p = gt.copy()
    if arm == "tilecode" and r.source == "bradbury" and r.tile_row == r.tile_row:  # a pattern that differs for every tile position
        i, j = int(r.tile_row), int(r.tile_col)
        p[10 + 20 * i : 16 + 20 * i + j, 10 + 30 * j : 30 + 30 * j + i] = True
        p[int(r.valid_h) - 4 : int(r.valid_h), int(r.valid_w) - 6 : int(r.valid_w)] = True
    return p, None


def write(root, arm, rows):
    folder, rng, kept = root / "preds" / arm, np.random.default_rng(1), {}
    folder.mkdir(parents=True)
    (folder / "arm.json").write_text(json.dumps({"arm": arm}))
    for split, g in rows.groupby("split"):
        (folder / split).mkdir()
        lines = []
        for r in g.itertuples():
            gt = truth(r)
            p, inst = predict(arm, gt, r, rng)
            cv2.imwrite(str(folder / split / f"{r.sample_id}.png"), p.astype(np.uint8) * 255)
            meta = {"sample_id": r.sample_id, "latency_ms": 1.0}
            if inst is not None and inst.any():
                cv2.imwrite(str(folder / split / f"{r.sample_id}.inst.png"), inst)
                meta["instances"] = [{"k": int(k), "score": 1.0} for k in np.unique(inst) if k]
            lines.append(json.dumps(meta))
            kept[r.sample_id] = gt, p, inst
        (folder / split / "meta.jsonl").write_text("\n".join(lines) + "\n")
    return kept


def records(rows, kept):
    return pd.DataFrame([dict(sample_id=r.sample_id, source=r.source) | ref.record(*kept[r.sample_id], int(r.valid_w), int(r.valid_h))
                         for r in rows.itertuples()])


def stitched(rows, kept, area):
    per, tiles = {}, []
    for name, t in rows.groupby("origin_id"):
        w, h = int(t.orig_width.iloc[0]), int(t.orig_height.iloc[0])
        g, p, cover = np.zeros((h, w), bool), np.zeros((h, w), bool), np.zeros((h, w), int)
        for r in t.itertuples():
            y, x, vh, vw = int(r.y0), int(r.x0), int(r.valid_h), int(r.valid_w)
            gt, pred, _ = kept[r.sample_id]
            g[y : y + vh, x : x + vw], p[y : y + vh, x : x + vw] = gt[:vh, :vw], pred[:vh, :vw]
            cover[y : y + vh, x : x + vw] += 1
            tiles.append(dict(gt_px=gt[:vh, :vw].sum(), pred_px=pred[:vh, :vw].sum()))
        assert (cover == 1).all(), name
        n = dict(tp=int((g & p).sum()), fp=int((p & ~g).sum()), fn=int((g & ~p).sum()))
        per[name] = dict(height=h, width=w, tiles=len(t)) | n | ref.pix(**n)
    total = {k: sum(v[k] for v in per.values()) for k in ("tp", "fp", "fn")}
    return dict(n_geotiffs=len(per), n_tiles=len(tiles), overall=total | ref.pix(**total),
                tile_presence=ref.presence(pd.DataFrame(tiles), area), per_geotiff=per)


@pytest.mark.parametrize("arm", ARMS)
def test_every_score_equals_the_reference(world, arm):
    folder, manifest = world
    root = folder / "root"
    rows = manifest[~flagged(manifest)]
    kept = write(root, arm, rows)

    def evaluate(*args):
        r = subprocess.run([sys.executable, str(REPO / "scripts/evaluate.py"), "--arm", arm, "--root", str(root), "--dataset", str(folder / "data"), *args],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]

    evaluate("--split", "val", "--select-presence")
    area, _ = ref.best_area(records(rows[rows.split == "val"], kept))
    evaluate("--split", "test")
    d = records(rows[rows.split == "test"], kept)
    by = {s: ref.group(d[d.source == s], area) for s in SOURCES}
    want = dict(n_images=len(d), presence_min_area_px=area, micro=ref.group(d, area), by_source=by, macro=ref.mean_tree(list(by.values())),
                stitched=stitched(rows[(rows.split == "test_full") | rows.in_test_full], kept, area))
    got = json.loads((root / "results" / f"{arm}__test.json").read_text())
    assert ref.leaves(want) > 100
    assert ref.diff(want, got) == []
