"""The mirrored zoom and shift for YOLO: labels must stay on the panels, also in the mirrored area."""

import random

import cv2
import numpy as np
import pytest

pytest.importorskip("ultralytics")
from ultralytics.utils.instance import Instances  # noqa: E402
from ultralytics.utils.ops import resample_segments  # noqa: E402

from solar.baselines.yolo_jitter import MirrorJitter, clip_polygon  # noqa: E402

S = 16  # subpixel factor of the reference drawing


def draw(polygons, size=512):
    out = np.zeros((size, size), np.uint8)
    for p in polygons:  # -0.5: OpenCV puts pixel centres at integers
        cv2.fillPoly(out, [np.round((p - 0.5) * S).astype(np.int32)], 1, shift=4)
    return out


def test_clip():
    square = np.array([[-10, -10], [10, -10], [10, 10], [-10, 10]], float)
    clipped = clip_polygon(square, 512)
    assert clipped.min(0).tolist() == [0, 0] and clipped.max(0).tolist() == [10, 10]
    assert len(clip_polygon(square - 100, 512)) == 0


def test_polygons_follow_the_image():
    rng = np.random.default_rng(0)
    for seed in range(40):
        random.seed(seed)
        polygons = []
        for _ in range(3):  # rotated rectangles, some at the border
            c, a, (w, h) = rng.uniform(30, 482, 2), rng.uniform(0, np.pi), rng.uniform(25, 120, 2)
            corners = np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2 @ [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]] + c
            polygons.append(clip_polygon(corners, 512).astype(np.float32))
        before = draw(polygons)
        segments = np.stack(resample_segments([p.copy() for p in polygons], 1000))
        boxes = np.concatenate([segments.min(1), segments.max(1)], 1)
        out = MirrorJitter(1.0)({"img": np.repeat(before[:, :, None] * 200, 3, 2), "cls": np.zeros((3, 1)),
                                 "instances": Instances(boxes, segments=segments, bbox_format="xyxy", normalized=False)})
        inst = out["instances"]
        moved, labels = out["img"][..., 0] > 100, draw(inst.segments) > 0
        assert (moved != labels).sum() <= 0.03 * (moved | labels).sum() + 30  # edges are rasterised differently
        assert len(out["cls"]) == len(inst) and inst.segments.min() >= 0 and inst.segments.max() <= 512
        assert np.allclose(inst.bboxes, np.concatenate([inst.segments.min(1), inst.segments.max(1)], 1), atol=0.6)


def test_image_without_panels():
    random.seed(0)
    empty = Instances(np.zeros((0, 4), np.float32), segments=np.zeros((0, 1000, 2), np.float32), bbox_format="xyxy", normalized=False)
    out = MirrorJitter(1.0)({"img": np.zeros((512, 512, 3), np.uint8), "cls": np.zeros((0, 1)), "instances": empty})
    assert len(out["instances"]) == 0 and len(out["cls"]) == 0
