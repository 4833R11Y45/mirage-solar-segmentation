"""Baseline code that can be checked without a trained model."""

import numpy as np
import pytest

from solar.baselines import predict, yolo
from solar.baselines.data import augment, training_rows


def detections(*rows):
    out = np.zeros((300, 38), np.float32)
    for i, (x0, y0, x1, y1, score, coeff) in enumerate(rows):
        out[i, :5], out[i, 6] = (x0, y0, x1, y1, score), coeff
    return out


PROTOS = np.zeros((32, 128, 128), np.float32)
PROTOS[0] = 1  # coefficient 0 > 0 means: the whole box is mask


def test_decode_fills_boxes_and_higher_score_wins():
    det = detections((0, 0, 20, 20, 0.5, 1), (10, 10, 30, 30, 0.9, 1), (100, 100, 120, 120, 0.8, -1), (200, 200, 210, 210, 0.1, 1))
    inst, out = yolo.decode(det, PROTOS, 0.25)
    assert [i["score"] for i in out] == pytest.approx([0.9, 0.5])
    assert (inst == 1).sum() == 400 and (inst == 2).sum() == 300 and inst[15, 15] == 1
    assert (inst > 0).sum() == 700  # negative mask and low score are gone


def test_decode_box_edges():
    # Ultralytics keeps pixels x with x0 <= x < x1.
    inst, _ = yolo.decode(detections((10.2, 10.0, 12.5, 11.0, 0.9, 1)), PROTOS, 0.25)
    assert np.argwhere(inst).tolist() == [[10, 11], [10, 12]]


def test_filtering_equals_decoding_at_the_higher_threshold():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 400, (300, 2))
    det = np.concatenate([xy, xy + rng.uniform(5, 100, (300, 2)), rng.random((300, 1)), np.zeros((300, 1)), rng.normal(size=(300, 32))], 1).astype(np.float32)
    protos = rng.normal(size=(32, 128, 128)).astype(np.float32)
    low = yolo.decode(det, protos, 0.01)
    for t in (0.2, 0.5, 0.9):
        a, b = yolo.filter_instances(*low, t), yolo.decode(det, protos, t)
        assert (a[0] == b[0]).all() and a[1] == b[1]


def test_threshold_search_matches_brute_force():
    rng = np.random.default_rng(1)
    search, scores, gts = predict.ThresholdSearch(), [], []
    for _ in range(3):
        gt = rng.random((512, 512)) < 0.1
        score = np.clip(gt * 0.3 + rng.random((512, 512)) * 0.7, 0, 1)
        search.add(predict.levels(score), gt, 400, 512)
        scores.append(score[:, :400]), gts.append(gt[:, :400])
    s, g = np.stack(scores), np.stack(gts)
    f1 = [2 * ((s >= t) & g).sum() / ((s >= t).sum() + g.sum()) for t in predict.GRID]
    assert search.f1() == pytest.approx(f1)
    assert search.best()[0] == predict.GRID[int(np.argmax(f1))]


def test_augment_keeps_image_mask_and_valid_aligned():
    rng = np.random.default_rng(2)
    mask, valid = np.zeros((512, 512), np.uint8), np.zeros((512, 512), np.uint8)
    mask[20:60, 30:120], valid[:300, :400] = 1, 1
    image = np.repeat(mask[:, :, None] * 200, 3, 2)
    for _ in range(20):
        i, m, v = augment(image, mask, valid, rng)
        assert ((i.mean(2) > 100) == (m > 0)).all() and m.sum() == mask.sum() and v.sum() == valid.sum()
        assert (v[m > 0] == 1).all()


@pytest.mark.parametrize("split", ["test", "test_full"])
def test_training_code_cannot_open_test(split):
    with pytest.raises(ValueError, match="may not read"):
        training_rows("/nonexistent", split)


def test_colour_jitter_is_mild_and_varies():
    image = np.random.default_rng(3).integers(60, 180, (512, 512, 3), dtype=np.uint8)
    empty = np.zeros((512, 512), np.uint8)
    means = [augment(image, empty, empty, np.random.default_rng(s))[0].mean() / image.mean() for s in range(50)]
    assert 0.78 < min(means) < 0.9 and 1.1 < max(means) < 1.22


def test_masks_are_thresholded_after_upsampling():
    # solar.tiling.resize (and any resize) of a boolean mask with interpolation dilates it. decode() must
    # upsample the float logits first: with logits -1 | +1 the edge then falls halfway, at x = 256.
    protos = PROTOS.copy()
    protos[0, :, :64] = -1
    inst, _ = yolo.decode(detections((0, 0, 512, 512, 0.9, 1)), protos, 0.25)
    assert (inst[:, :256] == 0).all() and (inst[:, 256:] == 1).all()


def test_doubtful_rows_never_reach_training(tmp_path):
    import pandas as pd

    from solar.baselines.data import SegmentationData, make_yolo_layout

    rows = [dict(sample_id=f"{split}_{k}", split=split, source="bdappv_ign", origin_id=k, region="1", has_panel=False,
                 suspect_negative=k == "suspect", no_imagery=k == "blank", in_test_full=False, valid_w=512, valid_h=512)
            for split in ("train", "val", "test") for k in ("good", "suspect", "blank")]
    pd.DataFrame(rows).to_csv(tmp_path / "manifest.csv", index=False)
    for r in rows:
        for d, name in (("images", "png"), ("yolo_seg/labels", "txt")):
            (tmp_path / d / r["split"]).mkdir(parents=True, exist_ok=True)
            (tmp_path / d / r["split"] / f"{r['sample_id']}.{name}").touch()
    layout = make_yolo_layout(tmp_path, tmp_path / "layout").parent
    for split in ("train", "val"):
        assert SegmentationData(tmp_path, split).rows["sample_id"].tolist() == [f"{split}_good"]
        assert [p.name for p in (layout / "images" / split).iterdir()] == [f"{split}_good.png"]
        assert [p.name for p in (layout / "labels" / split).iterdir()] == [f"{split}_good.txt"]
    assert "test" not in (layout / "data.yaml").read_text().replace(str(tmp_path), "")
    assert not (layout / "images" / "test").exists()


def test_threshold_is_tied_to_weights_labels_and_full_val(tmp_path, monkeypatch):
    import cv2
    import pandas as pd

    from solar.eval import contract

    data, weights = tmp_path / "data", tmp_path / "m.onnx"
    rows = []
    for split in ("val", "test"):
        for k in range(3):
            sid = f"{split}{k}"
            for kind in ("images", "masks"):
                (data / kind / split).mkdir(parents=True, exist_ok=True)
                m = np.zeros((512, 512, 3) if kind == "images" else (512, 512), np.uint8)
                m[: 50 * k, :100] = 255
                cv2.imwrite(str(data / kind / split / f"{sid}.png"), m)
            rows.append(dict(sample_id=sid, split=split, source="bdappv_ign", origin_id=sid, region="1", has_panel=k > 0,
                             suspect_negative=False, no_imagery=False, in_test_full=False, valid_w=512, valid_h=512))
    pd.DataFrame(rows).to_csv(data / "manifest.csv", index=False)

    class Bright:  # stands in for a model: probability = brightness
        def __init__(self, *a, **k): pass
        def raw(self, rgb, conf=0): return rgb[:, :, 0] / 255 * 0.8

    monkeypatch.setattr(predict, "Predictor", Bright)
    go = lambda split, limit=None: predict.run("a", "segformer", weights, split, data, tmp_path, limit=limit)  # noqa: E731
    weights.write_bytes(b"one")
    go("val", 2)
    with pytest.raises(RuntimeError, match="subset"):
        go("test")
    go("val")
    go("test")
    info = contract.read_arm("a", tmp_path)
    assert contract.check_settings(info, ["val", "test"]) == "recorded"
    weights.write_bytes(b"two")  # same path and size
    with pytest.raises(RuntimeError, match="other weights"):
        go("test")
    weights.write_bytes(b"one")
    mask = data / "masks" / "val" / "val1.png"
    cv2.imwrite(str(mask), np.roll(cv2.imread(str(mask), cv2.IMREAD_UNCHANGED), 9, 1))
    with pytest.raises(RuntimeError, match="labels changed"):
        go("test")


def test_jitter_moves_image_and_mask_together_and_is_off_by_default():
    mask = np.zeros((512, 512), np.uint8)
    mask[200:300, 220:320] = 1
    image = np.repeat(mask[:, :, None] * 200, 3, 2)
    plain = augment(image, mask, np.ones_like(mask), np.random.default_rng(1))
    assert plain[1].sum() == mask.sum()
    moved = 0
    for seed in range(20):
        x, m, v = augment(image, mask, np.ones_like(mask), np.random.default_rng(seed), jitter=1.0)
        bright = x.mean(2) > (x.mean(2).max() + x.mean(2).min()) / 2
        assert x.shape == (512, 512, 3) and v.all() and (bright != m).mean() < 0.01
        moved += abs(np.argwhere(m).mean(0) - 256).max() > 40
    assert moved > 10
