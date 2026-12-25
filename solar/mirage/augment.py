"""One training sample: augmented tile, instance boxes and masks. No JAX here, so worker processes start fast."""
import cv2
import numpy as np

from .data import image, mask

N, M = 64, 10  # instances per tile for heat/box, and (random subset) for masks
cv2.setNumThreads(1)


def sample(row, seed, jitter=0.0):
    """jitter: chance of a random zoom (0.75-1.33) and shift (up to 160 px) with mirrored borders. BDAPPV panels sit in the
    tile centre; without this a model can learn the position."""
    rng = np.random.default_rng(seed)
    rgb, gt = image(row), mask(row).astype(np.uint8)
    k, flip = rng.integers(4), rng.integers(2)
    rgb, gt = np.rot90(rgb, k), np.rot90(gt, k)
    if flip:
        rgb, gt = rgb[:, ::-1], gt[:, ::-1]
    if rng.random() < .8:
        f = rgb.astype(np.float32)
        mean = f.mean((0, 1), keepdims=True)
        f = (f - mean) * rng.uniform(.75, 1.3) + mean * rng.uniform(.75, 1.25) * rng.uniform(.95, 1.05, 3)
        rgb = np.clip(f, 0, 255).astype(np.uint8)
    rgb, gt = np.ascontiguousarray(rgb), np.ascontiguousarray(gt)
    if jitter and rng.random() < jitter:
        z = float(np.exp(rng.uniform(np.log(.75), np.log(4 / 3))))
        dx, dy = rng.uniform(-160, 160, 2)
        warp = np.float32([[z, 0, 256 * (1 - z) + dx], [0, z, 256 * (1 - z) + dy]])
        rgb = cv2.warpAffine(rgb, warp, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        gt = cv2.warpAffine(gt, warp, (512, 512), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT_101)
    boxes, used = np.zeros((N, 4), np.float32), np.zeros(N, np.float32)
    picked, masks = np.zeros(M, np.int32), np.zeros((M, 256, 256), np.float32)
    count, label, stats, _ = cv2.connectedComponentsWithStats(gt, connectivity=8)
    ids = list(rng.permutation([i for i in range(1, count) if stats[i][4] >= 4]))[:N]
    for n, i in enumerate(ids):
        x, y, w, h = stats[i][:4]
        boxes[n], used[n] = np.array([x, y, x + w, y + h]) / .512, 1
    for m in range(M):  # unused mask slots point at an unused box, which has weight 0
        picked[m] = m if m < len(ids) else N - 1
        if m < len(ids):
            masks[m] = cv2.resize((label == ids[m]).astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA)
    return rgb, boxes, used, picked, masks
