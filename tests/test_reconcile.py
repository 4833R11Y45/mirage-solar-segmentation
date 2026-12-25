import numpy as np
import pandas as pd
import pytest

from solar.data import reconcile


def box(x0, y0, x1, y1):
    m = np.zeros((512, 512), np.uint8)
    m[y0:y1, x0:x1] = 255
    return m


EMPTY = box(0, 0, 0, 0)


def run(masks, md5=None, blank=(), split=None):
    """Plan the merge of IGN samples A, B, ... that share one photo unless told otherwise."""
    ids = list("ABCDEFG"[: len(masks)])
    index = pd.DataFrame({
        "provider": "ign", "identifiant": ids, "md5": md5 or ["x"] * len(ids), "no_imagery": [i in blank for i in ids],
    })
    splits = dict(zip(ids, split or ["train"] * len(ids)))
    rows = {f"bdi_{i}": {"sample_id": f"bdi_{i}", "split": splits[i]} for i in ids}
    return reconcile.plan_updates(index, splits, rows, {("ign", i): m for i, m in zip(ids, masks)})


def test_empty_copy_takes_the_labelled_mask():
    panel = box(10, 10, 30, 20)
    updates, info = run([panel, EMPTY])
    assert list(updates) == ["bdi_B"]  # A already equals the union
    u = updates["bdi_B"]
    assert np.array_equal(u.mask, panel)
    row = u.record["manifest"]
    assert (row["has_panel"], row["panel_pixels"], row["n_instances"]) == (True, 200, 1)
    assert row["mask_merged"] is True
    assert [i["area_px"] for i in u.record["instances"]] == [200]
    assert info["groups_with_different_masks"] == info["samples_changed"] == 1


def test_disjoint_panels_are_all_kept():
    updates, _ = run([box(0, 0, 10, 10), box(100, 100, 120, 110)])
    assert set(updates) == {"bdi_A", "bdi_B"}
    for u in updates.values():
        assert u.record["manifest"]["panel_pixels"] == 300 and u.record["manifest"]["n_instances"] == 2


def test_similar_outlines_become_one_instance():
    updates, _ = run([box(10, 10, 30, 30), box(12, 10, 32, 30)])
    assert np.array_equal(updates["bdi_A"].mask, box(10, 10, 32, 30))
    assert np.array_equal(updates["bdi_A"].mask, updates["bdi_B"].mask)
    assert updates["bdi_A"].record["manifest"]["n_instances"] == 1


def test_three_members():
    updates, _ = run([box(0, 0, 5, 5), EMPTY, box(50, 0, 55, 5)])
    assert len(updates) == 3
    assert all(np.array_equal(u.mask, box(0, 0, 5, 5) | box(50, 0, 55, 5)) for u in updates.values())


def test_equal_masks_and_different_photos_are_left_alone():
    assert run([box(0, 0, 5, 5)] * 2)[0] == {}
    assert run([box(0, 0, 5, 5), EMPTY], md5=["x", "y"])[0] == {}


def test_placeholders_are_excluded():
    updates, info = run([box(0, 0, 5, 5), EMPTY], blank="AB")
    assert updates == {} and info["groups"] == 0


def test_group_across_splits_is_refused():
    with pytest.raises(ValueError, match="several splits"):
        run([box(0, 0, 5, 5), EMPTY], split=["train", "val"])


def test_suspect_negatives():
    index = pd.DataFrame([("google", "raw", True), ("ign", "raw", False), ("google", "merged", False), ("ign", "merged", False),
                          ("google", "emptyfile", False), ("ign", "emptyfile", True), ("google", "none", False),
                          ("ign", "none", False)], columns=["provider", "identifiant", "has_mask"])
    positive = {("google", "raw"), ("ign", "merged")}  # "merged" got its panels from an identical photo
    rows = [(f"{p}_{i}", i, (p, i) in positive) for p, i in zip(index.provider, index.identifiant)]
    assert reconcile.suspect_negatives(index, rows) == {"ign_raw", "google_merged", "google_emptyfile", "ign_emptyfile"}


def test_files_are_written_once_and_unknown_masks_refused(tmp_path):
    updates, _ = run([box(10, 10, 30, 20), EMPTY])
    mask, label = updates["bdi_B"].paths(tmp_path)
    for p in (mask, label):
        p.parent.mkdir(parents=True)
    reconcile.write_png(mask, EMPTY)
    label.write_text("")
    stale = reconcile.stale_files(tmp_path, updates)
    assert set(stale) == {mask, label}
    reconcile.write_files(stale)
    assert label.read_text().startswith("0 ")
    assert reconcile.stale_files(tmp_path, updates) == {}
    reconcile.write_png(mask, box(0, 0, 1, 9))
    with pytest.raises(RuntimeError, match="unexpected mask"):
        reconcile.stale_files(tmp_path, updates)
