import sys
from pathlib import Path

import pandas as pd
import pytest

from solar.eval.select import DATASET, load_manifest, select

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_fewlabel_splits import SIZES, nested_subsets  # noqa: E402


def check(subsets, rows):
    for small, large in zip(SIZES, SIZES[1:]):
        assert set(subsets[small]) < set(subsets[large])
    for n, ids in subsets.items():
        assert len(ids) == len(set(ids)) == n and set(ids) <= set(rows["sample_id"])
        part = rows[rows["sample_id"].isin(ids)]
        for keys in (["source"], ["source", "has_panel"]):
            want, got = rows.groupby(keys).size() / len(rows) * n, part.groupby(keys).size()
            assert (want - got.reindex(want.index, fill_value=0)).abs().max() < 2


def test_subsets_are_nested_and_proportional():
    rows = pd.DataFrame({"sample_id": [f"s{i:05d}" for i in range(9000)], "source": [("a", "b", "c")[i % 7 % 3] for i in range(9000)],
                         "has_panel": [i % 5 < 2 for i in range(9000)]})
    subsets = nested_subsets(rows)
    check(subsets, rows)
    assert subsets == nested_subsets(rows.sample(frac=1, random_state=1).reset_index(drop=True))


@pytest.mark.skipif(not (DATASET / "splits/fewlabel_100.txt").exists(), reason="few-label splits not made")
def test_files_match_the_script_and_avoid_val_and_test():
    rows, manifest = select("train"), load_manifest()
    files = {n: (DATASET / f"splits/fewlabel_{n}.txt").read_text().split() for n in SIZES}
    assert files == nested_subsets(rows)
    check(files, rows)
    held_out = set(manifest[manifest["split"] != "train"]["sample_id"])
    assert not held_out & set(files[max(SIZES)])


@pytest.mark.skipif(not (DATASET / "splits/fewlabel_100.txt").exists(), reason="few-label splits not made")
def test_training_repeats_only_the_listed_images(tmp_path):
    from solar.baselines.data import make_yolo_layout, training_rows

    ids = (DATASET / "splits/fewlabel_100.txt").read_text().split()
    rows = training_rows(DATASET, "train", ids=ids, epoch_images=300)
    assert rows["sample_id"].value_counts().to_dict() == dict.fromkeys(ids, 3)
    make_yolo_layout(DATASET, tmp_path / "layout", limit_val=5, ids=ids, epoch_images=300)
    images, labels = (sorted((tmp_path / "layout" / k / "train").iterdir()) for k in ("images", "labels"))
    assert [p.stem for p in images] == [p.stem for p in labels] and len(images) == 300
    assert {p.resolve().stem for p in images} == set(ids) and all(i.resolve().stem == b.resolve().stem for i, b in zip(images, labels))
    with pytest.raises(ValueError):
        training_rows(DATASET, "val", ids=ids)
