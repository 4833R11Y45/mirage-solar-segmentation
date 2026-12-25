"""Harness tests on synthetic predictions whose metrics are known by construction."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

from solar.eval import contract, metrics, score
from solar.eval.select import SOURCES, select, stitched_rows

ROOT = Path(__file__).resolve().parents[1]


def blank():
    return np.zeros((512, 512), bool)


def box(*boxes):
    m = blank()
    for x0, y0, x1, y1 in boxes:
        m[y0:y1, x0:x1] = True
    return m


def rec(gt, pred, inst=None, w=512, h=512):
    return metrics.image_record(gt, pred, inst, w, h)


def frame(*recs, source="bradbury"):
    return pd.DataFrame([{"sample_id": f"s{i}", "source": source, "origin_id": f"o{i}"} | r for i, r in enumerate(recs)])


def test_perfect_prediction():
    m = metrics.group_metrics(frame(rec(box((10, 10, 30, 30)), box((10, 10, 30, 30))), rec(blank(), blank())), 1)
    assert m["pixel"] == {"iou": 1, "precision": 1, "recall": 1, "f1": 1, "mean_image_iou_positive": 1}
    assert m["presence"] == {"precision": 1, "recall": 1, "f1": 1, "false_positive_rate": 0}
    assert m["instance"]["f1"] == m["instance_cc"]["f1"] == 1 and m["instance"]["count_mae"] == 0


def test_empty_prediction():
    m = metrics.group_metrics(frame(rec(box((10, 10, 30, 30)), blank())), 1)
    assert m["pixel"]["iou"] == m["pixel"]["f1"] == m["pixel"]["recall"] == 0
    assert m["pixel"]["precision"] is None and m["instance"]["precision"] is None
    assert m["instance"]["recall"] == 0 and m["instance"]["count_mae"] == 1


def test_all_negative_images_have_undefined_iou():
    m = metrics.group_metrics(frame(rec(blank(), blank())), 1)
    assert m["pixel"]["iou"] is None and m["presence"]["false_positive_rate"] == 0


def test_shifted_prediction():
    # 20x10 box shifted by 5 in x: intersection 15*10, union 25*10.
    r = rec(box((100, 50, 120, 60)), box((105, 50, 125, 60)))
    assert (r["tp"], r["fp"], r["fn"]) == (150, 50, 50) and sum(r[k] for k in ("tp", "fp", "fn", "tn")) == 512 * 512
    m = metrics.pixel_metrics(r)
    assert m["iou"] == pytest.approx(0.6) and m["precision"] == m["recall"] == m["f1"] == 0.75
    assert r["inst_tp"] == 1


def test_valid_region_is_all_that_counts():
    gt, pred = box((90, 10, 100, 20)), box((90, 10, 140, 20), (300, 300, 400, 400))
    r = rec(gt, pred, w=100, h=200)
    assert (r["tp"], r["fp"], r["fn"], r["tn"]) == (100, 0, 0, 100 * 200 - 100)
    assert r["inst_n_pred"] == 1 and r["inst_tp"] == 1
    assert rec(gt, pred)["fp"] == 400 + 10_000


def test_instance_matching():
    # A: IoU exactly 0.5, matches. B: IoU 0.4, no match. C missed. D false positive.
    gt = box((0, 0, 10, 10), (50, 0, 60, 10), (100, 0, 104, 20))
    pred = box((0, 0, 10, 5), (50, 0, 60, 4), (200, 200, 220, 220))
    r = rec(gt, pred)
    assert (r["n_gt"], r["inst_n_pred"], r["inst_tp"], r["inst_abs_err"]) == (3, 3, 1, 0)
    assert (r["n_gt_lt8"], r["n_gt_8to16"], r["inst_tp_lt8"], r["inst_tp_8to16"]) == (1, 2, 0, 1)


def test_one_prediction_matches_only_one_gt():
    # One blob over two GT boxes 2 px apart: IoU with each is 100/220 < 0.5, so no match.
    r = rec(box((0, 0, 10, 10), (12, 0, 22, 10)), box((0, 0, 22, 10)))
    assert (r["n_gt"], r["inst_n_pred"], r["inst_tp"]) == (2, 1, 0)


def test_instance_map_overrides_components():
    gt = box((0, 0, 20, 10))
    inst = np.zeros((512, 512), np.uint16)
    inst[0:10, 0:12], inst[0:10, 12:20], inst[400, 400:403] = 7, 300, 9  # the 3 px instance is dropped
    r = rec(gt, box((0, 0, 20, 10)), inst)
    assert (r["inst_n_pred"], r["inst_tp"]) == (2, 1)  # 120/200 = 0.6 matches, 80/200 does not
    assert (r["cc_n_pred"], r["cc_tp"]) == (1, 1) and r["inst_differs_from_mask"] == 1


def test_components_are_8_connected_and_at_least_4_px():
    m = blank()
    m[0, 0] = m[1, 1] = m[2, 2] = m[3, 3] = True  # diagonal: one component of 4
    m[100, 100:103] = True  # 3 px: dropped
    assert metrics.components(m).max() == 1


def test_size_bin_edges():
    gt = box((0, 0, 7, 40), (50, 0, 58, 40), (100, 0, 116, 40), (200, 0, 232, 40))
    r = rec(gt, gt)
    assert [r[f"n_gt_{b}"] for b, _, _ in metrics.SIZE_BINS] == [1, 1, 1, 1]


def test_micro_macro_and_missing_source():
    a = frame(rec(box((0, 0, 100, 100)), box((0, 0, 100, 100))), source="bdappv_google")
    b = frame(rec(box((0, 0, 10, 10)), blank()), source="bradbury")
    s = metrics.summarise(pd.concat([a, b]), 1)
    assert s["micro"]["pixel"]["iou"] == pytest.approx(10_000 / 10_100)
    assert s["macro"]["pixel"]["iou"] == 0.5 and s["macro_sources"] == ["bdappv_google", "bradbury"]
    assert s["macro"]["pixel"]["precision"] is None


def test_presence_threshold():
    recs = [rec(box((0, 0, 20, 20)), box((0, 0, 20, 20))), rec(box((0, 0, 20, 20)), box((0, 0, 10, 10))),
            rec(blank(), box((0, 0, 5, 5))), rec(blank(), blank())]
    df = frame(*recs)
    assert metrics.best_min_area(df) == (100, 1.0)
    assert metrics.presence_metrics(df, 1)["false_positive_rate"] == 0.5
    assert metrics.presence_metrics(df, 100)["false_positive_rate"] == 0


def test_bootstrap():
    good, bad = rec(box((0, 0, 10, 10)), box((0, 0, 10, 10))), rec(box((0, 0, 10, 10)), blank())
    same = metrics.bootstrap(frame(*[good] * 30), 200)
    assert (same["micro_iou"] == 1).all()
    df = frame(*[good, bad] * 100)
    b = metrics.bootstrap(df, 1000)
    lo, hi = metrics.interval(b["micro_iou"])  # binomial, p = 0.5, n = 200: sd 0.0354
    assert lo == pytest.approx(0.5 - 1.96 * 0.0354, abs=0.015) and hi == pytest.approx(0.5 + 1.96 * 0.0354, abs=0.015)
    again = metrics.bootstrap(df.sample(frac=1, random_state=1), 1000)
    assert (again["micro_iou"] == b["micro_iou"]).all()  # row order does not matter, so arms are paired
    df["origin_id"] = [f"o{i // 20}" for i in range(200)]
    df = df.assign(tp=np.where(np.arange(200) // 20 % 2, 100, 0), fn=np.where(np.arange(200) // 20 % 2, 0, 100))
    wide, narrow = (np.std(metrics.bootstrap(df, 500, cluster=c)["micro_iou"]) for c in ("origin_id", None))
    assert wide > 3 * narrow  # correlated tiles


# --- files on disk ---


@pytest.fixture
def world(tmp_path):
    """Dataset of 6 samples plus a 700x600 GeoTIFF of 4 tiles, two of them test_full."""
    data, rows = tmp_path / "data", []

    def add(sid, split, source, mask, **kw):
        for kind, arr in (("images", np.full((512, 512, 3), 90, np.uint8)), ("masks", (mask * 255).astype(np.uint8))):
            (data / kind / split).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(data / kind / split / f"{sid}.png"), arr)
        rows.append(dict(sample_id=sid, split=split, source=source, origin_id=sid, has_panel=mask.any(), region="1",
                         suspect_negative=False, no_imagery=False, in_test_full=False, tile_row=None, tile_col=None,
                         orig_width=400, orig_height=400, valid_w=512, valid_h=512) | kw)

    for split in ("val", "test"):
        for s in SOURCES[:2]:
            add(f"{s}_{split}_p", split, s, box((10, 10, 60, 60)))
            add(f"{s}_{split}_n", split, s, blank())
    add("doubtful", "test", SOURCES[0], blank(), suspect_negative=True)
    for r in range(2):
        for c in range(2):
            split, vw, vh = "test_full" if r else "test", 512 if c == 0 else 88, 512 if r == 0 else 188
            m = box((0, 0, 30, 30)) if r == 0 else blank()
            add(f"tif_{r}{c}", split, "bradbury", m, origin_id="tif", in_test_full=True, tile_row=r, tile_col=c,
                orig_width=600, orig_height=700, valid_w=vw, valid_h=vh)
    pd.DataFrame(rows).to_csv(data / "manifest.csv", index=False)
    return tmp_path


def predict(world, edit=lambda sid, m: m, splits=("val", "test", "test_full")):
    contract.write_json(world / "preds" / "a" / "arm.json", {"arm": "a"})
    for split in splits:
        w = contract.Writer("a", split, world)
        for p in sorted((world / "data" / "masks" / split).glob("*.png")):
            w.write(p.stem, edit(p.stem, contract.read_mask(p)), 5.0)
        w.close()


def run(world, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts/evaluate.py"), "--arm", "a", "--root", str(world),
                           "--dataset", str(world / "data"), "--draws", "50", *args], capture_output=True, text=True)


def test_excluded_rows_and_stitched_rows(world):
    test = select("test", world / "data")
    assert "doubtful" not in set(test["sample_id"]) and len(test) == 6
    assert len(stitched_rows(pd.read_csv(world / "data" / "manifest.csv"))) == 4


def test_cli_end_to_end(world):
    predict(world)
    r = run(world, "--split", "test")
    assert r.returncode != 0 and "--select-presence" in r.stderr
    assert run(world, "--split", "test", "--select-presence").returncode != 0
    assert run(world, "--split", "val", "--select-presence").returncode == 0
    r = run(world, "--split", "test")
    assert r.returncode == 0, r.stderr
    res = json.loads((world / "results" / "a__test.json").read_text())
    assert res["micro"]["pixel"]["iou"] == res["macro"]["pixel"]["iou"] == res["stitched"]["overall"]["iou"] == 1
    assert res["n_images"] == 6 and (world / "results" / "stitched" / "a" / "tif.png").exists()
    r = subprocess.run([sys.executable, str(ROOT / "scripts/compare.py"), "--root", str(world)], capture_output=True, text=True)
    assert r.returncode == 0 and "| a |" in r.stdout, r.stderr


def test_stitched_places_tiles_and_drops_padding(world):
    # Predict one extra 10x10 square in tile (1, 1): 5 columns of it lie beyond the image edge.
    predict(world, lambda sid, m: m | box((83, 100, 93, 110)) if sid == "tif_11" else m)
    out = score.score_stitched(pd.read_csv(world / "data" / "manifest.csv"), "a", world / "data", world, world / "view", 1)
    assert (out["overall"]["tp"], out["overall"]["fp"], out["overall"]["fn"]) == (1800, 50, 0)
    # 4 tiles, 2 with panels; the extra square makes one of the 2 empty tiles a false positive.
    assert out["n_tiles"] == 4 and out["positive_tile_share"] == 0.5
    assert out["tile_presence"]["false_positive_rate"] == 0.5


def test_contract_violations(world):
    rows = select("test", world / "data")
    go = lambda: score.score_split(rows, "a", "test", world / "data", world)  # noqa: E731
    predict(world)
    d = world / "preds" / "a" / "test"
    lines = (d / "meta.jsonl").read_text().splitlines()
    (d / "meta.jsonl").write_text("\n".join(lines[1:]) + "\n")
    with pytest.raises(contract.ContractError, match="no meta line"):
        go()
    predict(world)
    cv2.imwrite(str(d / "tif_00.png"), np.full((512, 512), 1, np.uint8))
    with pytest.raises(contract.ContractError, match="values other"):
        go()
    predict(world)
    (d / "tif_00.png").unlink()
    with pytest.raises(contract.ContractError, match="missing"):
        go()


def test_compare_refuses_arms_scored_on_different_labels(world):
    predict(world)
    run(world, "--split", "val", "--select-presence")
    path = world / "results" / "a__val.json"
    other = json.loads(path.read_text()) | {"arm": "b", "truth_hash": "something else"}
    (world / "results" / "b__val.json").write_text(json.dumps(other))
    r = subprocess.run([sys.executable, str(ROOT / "scripts/compare.py"), "--root", str(world), "--split", "val"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "different images or labels" in r.stderr


# --- regression tests for bookkeeping around the metrics ---


def ready(world, **arm):
    predict(world)
    contract.update_arm("a", world, **arm)
    assert run(world, "--split", "val", "--select-presence").returncode == 0


def refused(world, message, *args):
    r = run(world, "--split", "test", *args)
    return r.returncode != 0 and message in r.stderr


def result(world):
    return json.loads((world / "results" / "a__test.json").read_text())


def test_presence_area_is_refused_after_val_changed(world):
    ready(world)
    assert run(world, "--split", "test").returncode == 0
    predict_val = lambda edit: predict(world, edit, splits=("val",))  # noqa: E731
    thresholds = contract.read_arm("a", world)["thresholds"]
    predict_val(lambda sid, m: ~m)
    contract.update_arm("a", world, thresholds=thresholds)
    assert refused(world, "predictions_hash of val changed")
    predict_val(lambda sid, m: m)
    contract.update_arm("a", world, thresholds=thresholds)
    assert run(world, "--split", "test").returncode == 0
    mask = next((world / "data" / "masks" / "val").glob("*_p.png"))
    cv2.imwrite(str(mask), np.roll(cv2.imread(str(mask), cv2.IMREAD_UNCHANGED), 50, 1))
    assert refused(world, "truth_hash of val changed")


def test_presence_area_from_a_subset_is_refused_for_the_full_split(world):
    predict(world)
    assert run(world, "--split", "val", "--select-presence", "--limit", "2").returncode == 0
    assert refused(world, "chosen on 2 val images")
    assert run(world, "--split", "test", "--limit", "2").returncode == 0


def test_predictions_made_with_other_settings_are_refused(world):
    made = {"weights_sha256": "w1", "score": 0.3}
    ready(world, weights_sha256="w1", thresholds={"score": 0.3}, predictions=dict.fromkeys(("val", "test", "test_full"), made))
    assert run(world, "--split", "test").returncode == 0 and result(world)["prediction_settings"] == "recorded"
    contract.update_arm("a", world, predictions={"test": made | {"score": 0.5}})
    assert refused(world, "test predictions were made with")
    contract.update_arm("a", world, predictions={"test": made, "test_full": made | {"weights_sha256": "w0"}})
    assert refused(world, "test_full predictions were made with")
    contract.update_arm("a", world, predictions={"test_full": made}, thresholds={"score": 0.4})
    assert refused(world, "val predictions were made with")


def test_truth_hash_sees_moved_masks_and_test_full(world):
    ready(world)
    run(world, "--split", "test")
    before = result(world)
    for split, sid, key in (("test", "bdappv_ign_test_p", "test"), ("test_full", "tif_10", "full")):
        path = world / "data" / "masks" / split / f"{sid}.png"
        m = contract.read_mask(path)
        cv2.imwrite(str(path), (np.roll(m, 100, 1) if m.any() else box((0, 0, 9, 9))).astype(np.uint8) * 255)
        assert run(world, "--split", "test").returncode == 0
        after = result(world)
        assert (after["truth_hash"] != before["truth_hash"]) == (key == "test")
        assert (after["stitched"]["truth_hash"] != before["stitched"]["truth_hash"]) == (key == "full")
        before = after


def test_compare_refuses_different_test_full_labels_and_marks_missing_ones(world):
    ready(world, size_bytes=2_500_000)
    run(world, "--split", "test")
    r = result(world)
    other = world / "results" / "b__test.json"
    (world / "results" / "b__test.per_image.csv").write_bytes((world / "results" / "a__test.per_image.csv").read_bytes())
    go = lambda: subprocess.run([sys.executable, str(ROOT / "scripts/compare.py"), "--root", str(world)], capture_output=True, text=True)  # noqa: E731
    other.write_text(json.dumps(r | {"arm": "b", "stitched": r["stitched"] | {"truth_hash": "x"}}))
    assert "different test_full labels" in go().stderr
    other.write_text(json.dumps(r | {"arm": "b", "stitched": None}))
    assert go().returncode == 0
    t = pd.read_csv(world / "results" / "comparison__test.csv").set_index("arm")
    assert t["bradbury_full_scored"].to_dict() == {"a": "yes", "b": "NOT SCORED"}
    assert t.loc["a", "file_mb"] == 2.5  # size_bytes is accepted for file_bytes


def test_incomplete_test_full_is_an_error_unless_left_out_on_purpose(world):
    ready(world)
    (world / "preds" / "a" / "test_full" / "meta.jsonl").unlink()
    assert refused(world, "missing")
    assert run(world, "--split", "test", "--no-stitched").returncode == 0 and result(world)["stitched"] is None


def test_source_without_positives_is_undefined_whatever_is_predicted():
    good = frame(rec(box((0, 0, 10, 10)), box((0, 0, 10, 10))), source="bdappv_google")
    for pred in (blank(), box((0, 0, 1, 1))):
        s = metrics.summarise(pd.concat([good, frame(rec(blank(), pred))]), 1)
        assert s["by_source"]["bradbury"]["pixel"]["iou"] is None and s["macro"]["pixel"]["iou"] is None
        assert s["macro"]["instance"]["f1"] is None and s["micro"]["pixel"]["iou"] is not None
        df = pd.concat([good, frame(rec(blank(), pred))]).assign(sample_id=["a", "b"])
        assert metrics.interval(metrics.bootstrap(df, 50)["macro_iou"]) is None


def test_flagged_tile_in_a_stitched_image_is_an_error(world):
    m = pd.read_csv(world / "data" / "manifest.csv")
    m.loc[m["sample_id"] == "tif_10", "no_imagery"] = True
    with pytest.raises(ValueError, match="tif_10"):
        stitched_rows(m)


def test_instance_maps_must_agree_with_meta(tmp_path):
    inst = np.zeros((512, 512), np.uint16)
    inst[:10, :10] = 1
    cv2.imwrite(str(tmp_path / "s.png"), (inst > 0).astype(np.uint8) * 255)
    cv2.imwrite(str(tmp_path / "s.inst.png"), inst)
    assert contract.read_prediction(tmp_path, "s", {"instances": [{"k": 1}]})[1].max() == 1
    for instances, message in (([], "lists no instances"), ([{"k": 2}], "not in meta")):
        with pytest.raises(contract.ContractError, match=message):
            contract.read_prediction(tmp_path, "s", {"instances": instances})
    w = contract.Writer("a", "val", tmp_path)
    w.write("s", blank(), 1.0, np.zeros((512, 512), np.uint16), [])
    assert not (w.dir / "s.inst.png").exists()
    with pytest.raises(contract.ContractError, match="without instances"):
        w.write("s", blank(), 1.0, inst, [])


def test_shift_diagnostic_finds_a_known_offset():
    sys.path.insert(0, str(ROOT / "scripts"))
    from diagnose_shift import SHIFTS, shift_counts

    gt = box((100, 100, 120, 130))
    pred = box((101, 99, 121, 129))  # one px right and up: moving it by (-1, +1) restores it
    c = shift_counts(gt, pred, 512, 400)
    iou = c[:, 0] / c[:, 1]
    assert SHIFTS[int(iou.argmax())] == (-1, 1) and iou.max() == 1
