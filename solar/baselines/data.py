"""Training data for the baselines. Only ``train`` and ``val`` can be opened here."""

from __future__ import annotations

import hashlib
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from solar.eval.select import POOL, image_path, load_manifest, select
from solar.tiling import TILE

TRAIN_SPLITS = ("train", "val")


def training_rows(dataset: Path, split: str, limit: int | None = None, ids: list[str] | None = None,
                  epoch_images: int | None = None) -> pd.DataFrame:
    """Usable rows. ``ids`` keeps only these samples; ``epoch_images`` repeats the rows so that one epoch has that many images."""
    if split not in TRAIN_SPLITS:
        raise ValueError(f"training code may not read split {split!r}")
    rows = select(split, dataset, limit)
    if ids is not None:
        missing = set(ids) - set(rows["sample_id"])
        if missing or len(set(ids)) != len(ids):
            raise ValueError(f"{len(missing)} listed samples are not usable {split} rows, or some are listed twice")
        rows = rows[rows["sample_id"].isin(ids)].reset_index(drop=True)
    if epoch_images:
        if epoch_images % len(rows):
            raise ValueError(f"{epoch_images} images per epoch is not a multiple of {len(rows)}")
        rows = pd.concat([rows] * (epoch_images // len(rows)), ignore_index=True)
    return rows


def extra_rows(ids: list[str], pool: Path = POOL) -> pd.DataFrame:
    """Tiles to add to the training set. Only the ``pool`` split is allowed: its GeoTIFFs all belong to train."""
    rows = load_manifest(pool)
    rows = rows[(rows["split"] == "pool") & rows["sample_id"].isin(ids)].sort_values("sample_id").reset_index(drop=True)
    if len(rows) != len(ids):
        raise ValueError(f"{len(ids) - len(rows)} listed tiles are not in the pool, or some are listed twice")
    return rows


def subset_name(ids: list[str] | None) -> str | None:
    """Number of samples and a hash of their ids, to recognise a run on the same subset."""
    return None if ids is None else f"{len(ids)}-{hashlib.sha256(chr(10).join(sorted(ids)).encode()).hexdigest()[:12]}"


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"cannot read {path}")
    return image[:, :, ::-1].copy()


def jitter_matrix(rng: np.random.Generator) -> np.ndarray:
    """Affine matrix of a zoom about the tile centre (0.75 to 1.33) and a shift (up to 160 px), for cv2.warpAffine."""
    z = float(np.exp(rng.uniform(np.log(0.75), np.log(4 / 3))))
    c, (dx, dy) = TILE / 2 * (1 - z), rng.uniform(-160, 160, 2)
    return np.float32([[z, 0, c + dx], [0, z, c + dy]])


def augment(image: np.ndarray, mask: np.ndarray, valid: np.ndarray, rng: np.random.Generator, jitter: float = 0.0):
    """Flips, 90 degree rotations and mild colour changes.

    ``jitter`` is the chance of a zoom (0.75 to 1.33) and shift (up to 160 px) with mirrored borders, the same as in the
    Mirage training. BDAPPV photos are centred on the installation; without jitter a model can learn the position.
    """
    k = int(rng.integers(4))
    arrays = [np.rot90(a, k) for a in (image, mask, valid)]
    if rng.random() < 0.5:
        arrays = [a[:, ::-1] for a in arrays]
    image, mask, valid = arrays
    if jitter and rng.random() < jitter:
        warp = jitter_matrix(rng)
        image, mask, valid = (cv2.warpAffine(np.ascontiguousarray(a), warp, (TILE, TILE), flags=f, borderMode=cv2.BORDER_REFLECT_101)
                              for a, f in ((image, cv2.INTER_LINEAR), (mask, cv2.INTER_NEAREST), (valid, cv2.INTER_NEAREST)))
    # Brightness (sometimes per channel), contrast around the image mean, saturation: one affine colour map.
    gain = np.broadcast_to(rng.uniform(0.8, 1.2, 3 if rng.random() < 0.3 else 1), 3)
    contrast, saturation = rng.uniform(0.8, 1.2), rng.uniform(0.7, 1.3)
    image = np.ascontiguousarray(image)
    mean = float(np.mean(np.array(cv2.mean(image)[:3]) * gain))
    mix = saturation * np.eye(3) + (1 - saturation) / 3
    matrix = np.concatenate([mix @ np.diag(gain * contrast), np.full((3, 1), mean * (1 - contrast))], 1)
    return cv2.transform(image, matrix), mask.copy(), valid.copy()


class SegmentationData:
    """torch-style dataset of (uint8 CHW image, uint8 mask, uint8 valid) arrays."""

    def __init__(self, dataset: Path, split: str, limit: int | None = None, train: bool = False, seed: int = 0, jitter: float = 0.0,
                 ids: list[str] | None = None, epoch_images: int | None = None):
        self.rows = training_rows(dataset, split, limit, ids, epoch_images)
        self.dataset, self.split, self.train, self.seed, self.epoch = Path(dataset), split, train, seed, 0
        self.jitter = jitter

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        r = self.rows.iloc[i]
        image = read_rgb(image_path(self.dataset, self.split, r.sample_id))
        mask = cv2.imread(str(self.dataset / "masks" / self.split / f"{r.sample_id}.png"), cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise OSError(f"cannot read the mask of {r.sample_id}")
        mask = (mask > 0).astype(np.uint8)
        valid = np.zeros_like(mask)
        valid[: int(r.valid_h), : int(r.valid_w)] = 1
        if self.train:
            image, mask, valid = augment(image, mask, valid, np.random.default_rng((self.seed, self.epoch, i)), self.jitter)
        return image.transpose(2, 0, 1).copy(), mask, valid


def make_yolo_layout(dataset: Path, out: Path, limit_train: int | None = None, limit_val: int | None = None,
                     ids: list[str] | None = None, epoch_images: int | None = None, extra_ids: list[str] | None = None, pool: Path = POOL) -> Path:
    """Symlinked Ultralytics layout of the usable train and val rows, plus the pool tiles in ``extra_ids``. Returns data.yaml (it has no test entry)."""
    dataset, out = Path(dataset).resolve(), Path(out)
    if out.exists():
        if not (out / "data.yaml").exists():
            raise RuntimeError(f"{out} exists and is not a layout made by this function")
        shutil.rmtree(out)
    for split, limit in (("train", limit_train), ("val", limit_val)):
        for kind in ("images", "labels"):
            (out / kind / split).mkdir(parents=True)
        rows = training_rows(dataset, split, limit, *((ids, epoch_images) if split == "train" else ()))
        copies = rows.groupby("sample_id").cumcount()  # repeated rows need file names of their own
        for sid, k in zip(rows["sample_id"], copies):
            src, name = image_path(dataset, split, sid), f"{sid}__{k}" if k else sid
            os.symlink(src, out / "images" / split / (name + src.suffix))
            os.symlink(dataset / "yolo_seg" / "labels" / split / f"{sid}.txt", out / "labels" / split / f"{name}.txt")
    for sid in extra_rows(extra_ids, pool)["sample_id"] if extra_ids else ():
        pool = Path(pool).resolve()
        src = image_path(pool, "pool", sid)
        os.symlink(src, out / "images/train" / src.name)
        os.symlink(pool / "yolo_seg/labels/pool" / f"{sid}.txt", out / "labels/train" / f"{sid}.txt")
    (out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: solar_panel\n")
    return out / "data.yaml"
