"""Arguments that reach Ultralytics: fixed settings for the benchmark runs, none for ``stock``."""

import pytest

ultralytics = pytest.importorskip("ultralytics")

OWN = dict(cos_lr=True, degrees=0.0, fliplr=0.5, flipud=0.5, hsv_h=0.01, hsv_s=0.3, hsv_v=0.2, mosaic=0.5, close_mosaic=4, mixup=0.0, copy_paste=0.0, erasing=0.0)
COMMON = {"data", "resume", "epochs", "batch", "imgsz", "workers", "seed", "deterministic", "device", "project", "name", "exist_ok", "patience", "plots", "cache", "nms"}


class Stop(Exception):
    pass


def passed(monkeypatch, tmp_path, **kwargs):
    from solar.baselines import yolo

    seen = {}

    class Fake:
        def __init__(self, weights): ...
        def add_callback(self, *a): ...
        def train(self, **k):
            seen.update(k)
            raise Stop

    monkeypatch.setattr(ultralytics, "YOLO", Fake)
    monkeypatch.setattr(yolo, "make_yolo_layout", lambda *a: tmp_path / "data.yaml")
    with pytest.raises(Stop):
        yolo.train(tmp_path, tmp_path / "run", tmp_path / "layout", epochs=32, batch=64, **kwargs)
    return {k: v for k, v in seen.items() if k not in COMMON}


def test_stock_passes_no_augmentation_settings(monkeypatch, tmp_path):
    assert passed(monkeypatch, tmp_path, stock=True) == {}
    with pytest.raises(ValueError):
        passed(monkeypatch, tmp_path, stock=True, jitter=0.7)


def test_benchmark_settings_are_unchanged(monkeypatch, tmp_path):
    assert passed(monkeypatch, tmp_path) == OWN | {"scale": 0.1, "translate": 0.1}
    jit = passed(monkeypatch, tmp_path, jitter=0.7)
    assert jit.pop("trainer") and jit == OWN | {"scale": 0.0, "translate": 0.0}
