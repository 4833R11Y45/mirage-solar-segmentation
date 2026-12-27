"""Bradbury tiles outside solar512: choice of the complete images, hard and random empty tiles, and training with extra tiles."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from solar.data import bradbury
from solar.eval.select import DATASET, POOL, load_manifest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from build_bradbury_pool import left_out, whole_images  # noqa: E402
from geotiff_breakdown import paired  # noqa: E402
from mine_hard_negatives import pick  # noqa: E402


def fake():
    cities = [c for c in bradbury.CITIES for _ in range(20)]
    scans = {f"i{k:03d}": {"city": c, "n_polygons": k % 3, "panel": [5, 0, 0, 0] if k % 3 else [0] * 4, "blank": [False] * 4} for k, c in enumerate(cities)}
    return scans, bradbury.split_images(scans)


def test_complete_images_follow_the_rule_of_test_full():
    scans, splits = fake()
    chosen, full = bradbury.select_tiles(scans, splits)
    assert whole_images(scans, splits, "test") == full
    whole = whole_images(scans, splits, "val")
    assert {splits[n] for n in whole} == {"val"}
    used = {(n, i) for n, t in chosen.items() for i in t}
    rest = left_out(scans, splits, used)
    assert not used & {(n, i) for n, t in rest.items() for i in t}
    for name, tiles in rest.items():
        assert set(tiles.values()) == {"pool" if splits[name] == "train" else "val_full"}
    for name in [n for n in scans if splits[n] == "train"] + whole:
        assert set(rest.get(name, {})) | set(chosen.get(name, {})) == set(range(4))


def test_hard_tiles_are_empty_and_the_control_has_the_same_size():
    rows = pd.DataFrame({"sample_id": [f"t{i:03d}" for i in range(100)], "has_panel": [i < 10 for i in range(100)], "pred_px": [i % 5 for i in range(100)]})
    hard, control = pick(rows, 3)
    assert len(hard) == len(control) == len(set(control)) == 36
    assert not hard["has_panel"].any() and hard["pred_px"].min() == 3 and hard["pred_px"].is_monotonic_decreasing
    assert min(control) >= "t010" and control == pick(rows.sample(frac=1, random_state=1), 3)[1]


def test_paired_interval_covers_the_difference():
    base = {"arm": "a", "per_image": {f"g{i}": [100, 50 + i, 20] for i in range(12)}, "alarms_per_image": {f"g{i}": 4 for i in range(12)}}
    better = {"arm": "b", "alarms_per_image": {f"g{i}": 3 for i in range(12)}, "per_image": {k: [tp, fp - 20, fn] for k, (tp, fp, fn) in base["per_image"].items()}}
    d = paired("a", better, base)
    assert 0 < d["lo"] < d["iou_diff"] < d["hi"] and (d["geotiffs_better"], d["geotiffs_worse"]) == (12, 0)
    assert d["alarms_diff"] == -12 and d["alarms_interval"] == [-12, -12]


@pytest.mark.skipif(not (POOL / "manifest.csv").exists(), reason="pool not built")
def test_pool_lies_in_training_images_only(tmp_path):
    from solar.baselines.data import extra_rows, make_yolo_layout

    pool, main = load_manifest(POOL), load_manifest(DATASET)
    assert not set(pool["sample_id"]) & set(main["sample_id"])
    by_split = {s: set(g["origin_id"]) for s, g in main[main["source"] == "bradbury"].groupby("split")}
    for split, other in (("pool", "train"), ("val_full", "val")):
        names = set(pool[pool["split"] == split]["origin_id"])
        assert not names & set().union(*(v for s, v in by_split.items() if s != other))
    ids = pool[pool["split"] == "pool"]["sample_id"].iloc[:3].tolist()
    make_yolo_layout(DATASET, tmp_path / "layout", limit_train=6, limit_val=2, extra_ids=ids)
    for kind in ("images", "labels"):
        files = list((tmp_path / "layout" / kind / "train").iterdir())
        assert len(files) == 9 and all(f.exists() for f in files) and set(ids) <= {f.stem for f in files}
    with pytest.raises(ValueError):
        extra_rows([pool[pool["split"] == "val_full"]["sample_id"].iloc[0]])
    assert np.all(pool["panel_pixels"] == 0)
