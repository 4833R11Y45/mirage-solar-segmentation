"""Published-protocol scoring. The synthetic part always runs; the counts need the BDAPPV files."""

import numpy as np
import pandas as pd
import pytest

from solar.eval import published
from solar.eval.contract import ContractError
from solar.eval.select import RAW
from solar.tiling import plan_stretch, split_image

SOURCE = RAW / "BDAPPV" / "extracted"


def test_resize_undoes_the_enlargement():
    mask = np.random.default_rng(0).random((400, 400)) > 0.5
    big = split_image(np.where(mask, 255, 0).astype(np.uint8), plan=plan_stretch(400, 400), method="nearest")[0][0]
    assert (published.to_original(big > 0) == mask).all()


def test_batch_mean_is_not_the_pooled_value():
    # 8 images at IoU 1 with one pixel each, then a last batch of 1 image with 100 pixels and IoU 0.5.
    df = pd.DataFrame({"tp": [1] * 8 + [50], "fp": 0, "fn": [0] * 8 + [50], "cc_tp": 1, "cc_n_pred": 1, "n_gt": 1})
    assert published.batch_means(df) == pytest.approx({"batch_iou": 0.75, "batch_f1": (1 + 2 / 3) / 2})
    assert published.pooled(df)["iou"] == pytest.approx(58 / 108)
    assert published.pooled(df)["instance_f1"] == 1


def test_wrong_number_of_positives_is_refused(tmp_path):
    (tmp_path / "ign").mkdir()
    (tmp_path / "ign" / "metadata.csv").write_text("identifiant,has_mask,split\nA,True,test\n")
    with pytest.raises(ContractError, match="1239"):
        published.official_positives(tmp_path, "ign")


@pytest.mark.skipif(not (SOURCE / "ign" / "metadata.csv").exists(), reason="BDAPPV files not present")
@pytest.mark.parametrize("provider, n", [("google", 1935), ("ign", 1239)])
def test_official_counts(provider, n):
    ids = published.official_positives(SOURCE, provider)
    assert len(ids) == n and all((SOURCE / provider / "test" / "mask" / f"{i}.png").exists() for i in ids[:20])


def test_incomplete_predictions_are_skipped_not_scored(monkeypatch):
    ids = ["a", "b", "c"]
    monkeypatch.setattr(published, "official_positives", lambda source, provider: ids)
    monkeypatch.setattr(published.contract, "read_meta", lambda arm, split, root: {"bdg_a": {}})
    with pytest.raises(published.Incomplete, match="1 of the 3 official google"):
        published.bdappv_records("arm", "google", None, None)
