"""Off-centre test: BDAPPV photos are centred on the installation, so a model can score well by knowing where to look.

Image and mask are moved together by a fixed offset and scored with unchanged thresholds. This is the only
definition of the shift; every arm uses it. Predictions of shifted tiles are the split ``<split>_shift96`` of the contract.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from solar.eval import contract, metrics
from solar.eval.contract import ContractError
from solar.eval.select import select
from solar.tiling import TILE

OFFSET = 96
SPLITS = ("val", "test")
FILLS = ("mirror", "flat")


def shifted(a: np.ndarray, by: int = OFFSET, fill: str = "mirror") -> np.ndarray:
    """Tile content moved down and right by ``by`` px, with mirrored borders.

    ``fill="flat"`` leaves the uncovered border black. The frame of the photo then stays visible, and a model that has learned
    "the panel is in the middle of the photo" still finds it: a diagnostic, not a substitute for the mirrored test.
    """
    if fill == "flat" and by:
        out = np.zeros_like(a)
        out[by:, by:] = a[:-by, :-by]
        return out
    if fill not in FILLS:
        raise ValueError(f"unknown fill {fill!r}")
    return np.pad(a, ((by, 0), (by, 0)) + ((0, 0),) * (a.ndim - 2), mode="reflect")[:TILE, :TILE] if by else a


def split_name(split: str, fill: str = "mirror") -> str:
    return f"{split}_shift{OFFSET}" + ("" if fill == "mirror" else f"_{fill}")


def shift_rows(split: str, dataset: Path, limit: int | None = None, manifest: pd.DataFrame | None = None) -> pd.DataFrame:
    """The usable BDAPPV rows. Bradbury tiles are cut on a grid, so nothing is centred there."""
    if split not in SPLITS:
        raise ValueError(f"no off-centre test for split {split!r}")
    rows = select(split, dataset, limit, manifest)
    return rows[rows["source"].str.startswith("bdappv")].reset_index(drop=True)


def score_shift(arm: str, split: str, manifest: pd.DataFrame, dataset: Path, root: Path, limit: int | None = None, workers: int = 4,
                fill: str = "mirror") -> dict:
    """Pooled pixel IoU of the same samples, centred and off-centre, per source."""
    rows, folder = shift_rows(split, dataset, limit, manifest), contract.arm_dir(arm, root)
    names = (split, split_name(split, fill))
    for name in names:
        missing = set(rows["sample_id"]) - set(contract.read_meta(arm, name, root))
        if missing:
            raise ContractError(f"{arm}/{name}: {len(missing)} of {len(rows)} samples have no prediction, e.g. {min(missing)}")

    def one(sid: str) -> list[int]:
        gt, out = contract.read_mask(Path(dataset) / "masks" / split / f"{sid}.png"), []
        for name, truth in zip(names, (gt, shifted(gt, fill=fill))):
            pred = contract.read_mask(folder / name / f"{sid}.png")
            out += [int((truth & pred).sum()), int((~truth & pred).sum()), int((truth & ~pred).sum())]
        return out

    with ThreadPoolExecutor(workers) as pool:
        counts = np.array(list(pool.map(one, rows["sample_id"])))
    result = {}
    for source in sorted(set(rows["source"])):
        c = counts[(rows["source"] == source).to_numpy()].sum(0).tolist()
        centred, off = (metrics.pixel_metrics(dict(zip(("tp", "fp", "fn"), v)))["iou"] for v in (c[:3], c[3:]))
        result[source] = {"n": int((rows["source"] == source).sum()), "centred_iou": centred, "off_centre_iou": off,
                          "change": None if None in (centred, off) else off - centred}
    return result
