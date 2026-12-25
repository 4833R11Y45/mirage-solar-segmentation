"""Zoom and shift with mirrored borders for Ultralytics segmentation training.

Ultralytics shifts images on a grey background and pastes whole photos into mosaics. The photo frame stays visible, so a
model can still learn that BDAPPV panels sit in the centre of the photo. This transform is the one used for the other models
(``solar.baselines.data.jitter_matrix``). Panels in the mirrored area are labelled as well.
"""

from __future__ import annotations

import random

import cv2
import numpy as np
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.utils.instance import Instances
from ultralytics.utils.ops import resample_segments

from solar.baselines.data import jitter_matrix

MIN_SIDE = 2.0  # px; smaller remains of a clipped instance are dropped, as Ultralytics does


def clip_polygon(p: np.ndarray, size: float) -> np.ndarray:
    """Polygon clipped to the square [0, size]^2 (Sutherland-Hodgman). May be empty."""
    for axis in (0, 1):
        for sign, bound in ((1, 0.0), (-1, -size)):
            if len(p) == 0:
                return p
            d = sign * p[:, axis] - bound  # >= 0 is inside
            q, e = np.roll(p, -1, 0), np.roll(d, -1)
            cross = (d >= 0) != (e >= 0)
            t = np.where(cross, d / np.where(cross, d - e, 1), 0)[:, None]
            pairs = np.stack([p, p + t * (q - p)], 1).reshape(-1, 2)  # each point, then the crossing after it
            p = pairs[np.stack([d >= 0, cross], 1).ravel()]
    return p


def warp_polygons(polygons: np.ndarray, warp: np.ndarray, size: int) -> tuple[list[np.ndarray], list[int]]:
    """Polygons (n, m, 2) in pixel coordinates after cv2.warpAffine with BORDER_REFLECT_101, and the source index of each.

    A pixel centre is at +0.5 here and at integers for OpenCV, hence the mirror axes at 0.5 and size - 0.5.
    """
    out, source = [], []
    z, shift = warp[0, 0], warp[:, 2]
    for i, polygon in enumerate(polygons):
        for fx in (None, 1.0, 2 * size - 1.0):
            for fy in (None, 1.0, 2 * size - 1.0):
                p = polygon.astype(np.float64).copy()
                for axis, f in ((0, fx), (1, fy)):
                    if f is not None:
                        p[:, axis] = f - p[:, axis]
                p = z * (p - 0.5) + shift + 0.5
                lo, hi = p.min(0), p.max(0)
                if (hi <= 0).any() or (lo >= size).any():
                    continue
                if (lo < 0).any() or (hi > size).any():
                    p = clip_polygon(p, size)
                if len(p) >= 3 and (np.ptp(p, axis=0) >= MIN_SIDE).all():
                    out.append(np.clip(p, 0, size).astype(np.float32))
                    source.append(i)
    return out, source


class MirrorJitter:
    """Ultralytics transform: with probability ``p``, zoom and shift image, polygons and boxes together."""

    def __init__(self, p: float):
        self.p = p

    def __call__(self, labels: dict) -> dict:
        if random.random() >= self.p:
            return labels
        warp = jitter_matrix(np.random.default_rng(random.getrandbits(64)))
        h, w = labels["img"].shape[:2]
        if h != w:
            raise ValueError(f"expected a square image, got {h}x{w}")
        labels["img"] = cv2.warpAffine(labels["img"], warp, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        old = labels["instances"]
        old.denormalize(w, h)
        if len(old) == 0:
            return labels
        polygons, source = warp_polygons(old.segments, warp, w)
        points = old.segments.shape[1]
        boxes = np.array([[*p.min(0), *p.max(0)] for p in polygons], np.float32).reshape(-1, 4)
        segments = np.stack(resample_segments(polygons, points)) if polygons else np.zeros((0, points, 2), np.float32)
        labels["instances"] = Instances(boxes, segments=segments, bbox_format="xyxy", normalized=False)
        labels["cls"] = labels["cls"][source]
        return labels


class JitterDataset(YOLODataset):
    jitter = 0.0

    def build_transforms(self, hyp):  # called again when mosaic is switched off
        transforms = super().build_transforms(hyp)
        transforms.insert(-1, MirrorJitter(self.jitter))  # last step before formatting
        return transforms


def trainer(p: float) -> type[SegmentationTrainer]:
    """Trainer class whose training images get MirrorJitter with probability ``p``."""

    class JitterTrainer(SegmentationTrainer):
        def build_dataset(self, img_path, mode="train", batch=None):
            data = super().build_dataset(img_path, mode, batch)
            if mode == "train":
                data.__class__ = JitterDataset
                data.jitter = p
                data.transforms.insert(-1, MirrorJitter(p))
            return data

    return JitterTrainer
