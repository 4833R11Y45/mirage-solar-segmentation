import cv2
import numpy as np

from solar.data.labels import find_instances, yolo_lines


def ultralytics_fill(text: str, size: int = 512) -> np.ndarray:
    """What Ultralytics does with a label: scale, truncate to int, fill."""
    mask = np.zeros((size, size), np.uint8)
    for line in text.splitlines():
        pts = np.array(line.split()[1:], dtype=np.float32).reshape(-1, 2) * size
        cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
    return mask


def blobs(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = cv2.GaussianBlur(rng.random((512, 512)).astype(np.float32), (0, 0), 6)
    return np.where(noise > np.quantile(noise, 0.9), 255, 0).astype(np.uint8)


def test_yolo_polygons_reproduce_the_mask():
    for seed in range(5):
        mask = blobs(seed)
        instances, dropped = find_instances(mask)
        assert dropped == 0 or dropped < len(instances)
        expected = np.zeros_like(mask)
        for i in instances:
            if i.polygon is not None:
                comp = np.zeros_like(mask)
                comp[i.pixels] = 1
                cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.fillPoly(expected, cs, 255)
        assert np.array_equal(ultralytics_fill(yolo_lines(instances, 512)), expected)


def test_bbox_area_and_corners():
    mask = np.zeros((512, 512), np.uint8)
    mask[0:10, 0:20] = 255
    mask[500:512, 490:512] = 255
    (a, b), dropped = find_instances(mask)
    assert dropped == 0
    assert a.bbox == (0, 0, 20, 10) and a.area_px == 200
    assert b.bbox == (490, 500, 512, 512) and b.area_px == 264
    assert np.array_equal(ultralytics_fill(yolo_lines([a, b], 512)), mask)


def test_tiny_components_are_dropped_and_diagonals_join():
    mask = np.zeros((512, 512), np.uint8)
    mask[5, 5:8] = 255  # 3 px
    mask[50, 50:54] = 255  # 4 px line: instance, but no polygon area
    mask[100:103, 100:103] = 255
    mask[103:106, 103:106] = 255  # touches the block above at a corner
    instances, dropped = find_instances(mask)
    assert dropped == 1
    assert [i.area_px for i in instances] == [4, 18]
    assert instances[0].polygon is None
    assert yolo_lines(instances, 512).count("\n") == 1


def test_hole_is_counted():
    mask = np.zeros((512, 512), np.uint8)
    mask[10:30, 10:30] = 255
    mask[15:20, 15:20] = 0
    (i,), _ = find_instances(mask)
    assert i.area_px == 375 and i.hole_px == 25
