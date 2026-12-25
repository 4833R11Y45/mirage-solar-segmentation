"""The Mirage scripts on a dataset built with --sample, which does not hold the frozen val tiles."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
data = pytest.importorskip("solar.mirage.data")
FROZEN = json.loads((REPO / "solar/mirage/val_subsets.json").read_text())


def small_manifest():
    rows = [{"sample_id": f"{split}_{source}_{n}", "split": split, "source": source, "has_panel": n % 5 < 2, "suspect_negative": False, "no_imagery": False,
             "origin_id": f"{split}_tiff" if source == "bradbury" else f"{split}_{n // 2 if n < 6 else f'{source}_{n}'}"}
            for split in ("train", "val", "test") for source in data.SOURCES for n in range(24 if source == "bradbury" else 80)]
    return pd.DataFrame(rows)


@pytest.fixture
def sample(tmp_path, monkeypatch):
    rows = small_manifest(); rows.to_csv(tmp_path / "manifest.csv", index=False)
    pos = rows[rows.has_panel]
    pd.DataFrame({"sample_id": pos.sample_id, "x0": 10, "y0": 10, "x1": 50, "y1": 40, "area_px": 1200}).to_csv(tmp_path / "instances.csv", index=False)
    monkeypatch.setattr(data, "ROOT", tmp_path)
    return tmp_path


def test_val_subsets_fall_back_to_tiles_of_the_dataset(sample):
    with pytest.warns(UserWarning, match="frozen val tiles are not in this dataset"):
        report, tune = data.val_subsets()
    for rows in (report, tune):
        assert set(rows.split) == {"val"} and set(rows.source) == set(data.SOURCES) and rows.has_panel.nunique() == 2 and rows.sample_id.is_unique
    assert not set(report.sample_id) & set(tune.sample_id)
    homes = [set(r[r.source != "bradbury"].origin_id) for r in (report, tune)]
    assert not homes[0] & homes[1]
    with pytest.warns(UserWarning):
        assert all(a.equals(b) for a, b in zip(data.val_subsets(), (report, tune)))


def test_balanced_takes_what_there_is(sample):
    with pytest.warns(UserWarning, match="instead of"):
        rows = data.balanced(data.eval_rows("train"), 100, 0)
    assert rows.sample_id.is_unique and set(rows.source) == set(data.SOURCES)


@pytest.mark.parametrize("limit", (12, 48))
def test_limit_is_the_subset_evaluate_scores(sample, limit):
    from solar.eval.select import select
    rows = data.eval_rows("val", limit)
    assert len(rows) == limit and list(rows.sample_id) == list(select("val", sample, limit).sample_id) and set(rows.source) == set(data.SOURCES)


def test_make_jsonl_runs_on_a_sample(sample):
    out = sample / "jsonl"
    done = subprocess.run([sys.executable, REPO / "scripts/mirage_make_jsonl.py", "--out", out], env={**os.environ, "SOLAR512": str(sample), "SOLAR_WORK": str(sample)}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    lines = {k: [json.loads(x)["image"] for x in open(out / f"{k}.jsonl")] for k in ("train", "validation", "test")}
    assert all("/train/" in x for x in lines["train"]) and all("/val/" in x for x in lines["validation"] + lines["test"])
    assert len(lines["validation"]) % 16 == 0 and lines["validation"] and lines["test"]


@pytest.mark.parametrize("limit", (None, 12))
def test_cutoff_sweep_and_record(sample, limit):
    from PIL import Image
    arm = sample / "preds/x"; (arm / "val").mkdir(parents=True); (sample / "masks/val").mkdir(parents=True)
    pd.read_csv(sample / "manifest.csv").assign(valid_w=512, valid_h=512).to_csv(sample / "manifest.csv", index=False)
    panel = np.zeros((512, 512), np.uint8); panel[10:40, 10:50] = 1; lines = []
    for r in data.eval_rows("val").itertuples():
        Image.fromarray(panel * 255 * r.has_panel).save(sample / f"masks/val/{r.sample_id}.png")
    for r in data.eval_rows("val", 12).itertuples():  # a correct panel at .6 and, on empty tiles, a false one at .3
        Image.fromarray(panel.astype(np.uint16)).save(arm / f"val/{r.sample_id}.inst.png")
        lines.append(json.dumps({"sample_id": r.sample_id, "instances": [{"k": 1, "score": .6 if r.has_panel else .3}]}))
    (arm / "val/meta.jsonl").write_text("\n".join(lines) + "\n")
    (arm / "arm.json").write_text(json.dumps({"arm": "x", "weights_sha256": "0", "mask_rule": {"min_score": .3}}))
    more = ["--limit", str(limit)] if limit else []
    go = lambda *a: subprocess.run([sys.executable, REPO / "scripts/mirage_cutoff.py", *map(str, a), *more], env={**os.environ, "SOLAR512": str(sample), "SOLAR_WORK": str(sample)}, capture_output=True, text=True)  # noqa: E731
    swept = go("sweep", arm)
    if limit is None:  # full val is required without --limit
        assert swept.returncode != 0 and "have no prediction" in swept.stderr
        return
    assert swept.returncode == 0, swept.stderr
    assert "mean of sources 1.000" in swept.stdout and .3 < float(swept.stdout.split("cut-off ")[1].split()[0]) <= .6
    assert go("record", arm, "val").returncode == 0
    info = json.loads((arm / "arm.json").read_text())
    assert info["predictions"]["val"]["limit"] == 12 and "12 val tiles" in info["thresholds"]["score_chosen"]


@pytest.mark.skipif(not (data.ROOT / "manifest.csv").exists() or not set(FROZEN["report"] + FROZEN["tune"]) <= set(pd.read_csv(data.ROOT / "manifest.csv", usecols=["sample_id"]).sample_id), reason="full dataset not built")
def test_full_dataset_keeps_the_frozen_tiles(recwarn):
    report, tune = data.val_subsets()
    assert list(report.sample_id) == FROZEN["report"] and list(tune.sample_id) == FROZEN["tune"]
    assert not [w for w in recwarn if "frozen" in str(w.message)]
