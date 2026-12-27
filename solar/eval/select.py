"""Which samples are used. Every training, prediction and scoring script gets its rows here."""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]


def setting(name: str) -> Path | None:
    """A folder from the environment variable ``name``, else from the ``name=...`` line of the untracked local.env in the repository root."""
    value, local = os.environ.get(name, ""), REPO / "local.env"
    for line in local.read_text().splitlines() if not value and local.exists() else ():
        if line.strip().startswith(f"{name}="):
            value = line.split("=", 1)[1].strip().strip("\"'")
    return Path(value).expanduser() if value else None


def work_folder() -> Path:
    """SOLAR_WORK: where data, runs, predictions and results live. The commands of this repository stop without it; imports elsewhere get <repository>/work."""
    folder, program = setting("SOLAR_WORK"), sys.argv[0] if sys.argv else ""
    ours = program == "-c" or (program and Path(program).resolve().is_relative_to(REPO)) or Path(program).name == "modal" or "modal/__main__" in program
    if folder is None and ours and not {"-h", "--help"} & set(sys.argv):
        sys.exit("error: SOLAR_WORK is not set. Copy local.env.example to local.env, enter your folder, and run: set -a; . ./local.env; set +a")
    return folder or REPO / "work"


WORK = work_folder()
RAW = setting("SOLAR_RAW") or REPO  # holds BDAPPV/ and Bradbury/ as downloaded
DATASET = setting("SOLAR512") or WORK / "solar512"
POOL = WORK / "solar512_pool"  # Bradbury tiles outside solar512 (scripts/build_bradbury_pool.py)
POOL_SPLITS = ("pool", "val_full")
SOURCES = ("bdappv_google", "bdappv_ign", "bradbury")


def load_manifest(dataset: Path = DATASET) -> pd.DataFrame:
    return pd.read_csv(Path(dataset) / "manifest.csv", dtype={"sample_id": str, "origin_id": str, "region": str})


def excluded(rows: pd.DataFrame) -> pd.Series:
    """Label-doubtful BDAPPV rows, dropped from training, validation and test for every model."""
    return rows["suspect_negative"].astype(bool) | rows["no_imagery"].astype(bool)


def select(split: str, dataset: Path = DATASET, limit: int | None = None, manifest: pd.DataFrame | None = None) -> pd.DataFrame:
    """Usable rows of a split, sorted by sample_id. ``limit`` takes a fixed stratified subset."""
    rows = load_manifest(dataset) if manifest is None else manifest
    rows = rows[(rows["split"] == split) & ~excluded(rows)].sort_values("sample_id").reset_index(drop=True)
    if len(rows) == 0:
        raise ValueError(f"no usable rows for split {split!r} in {dataset}")
    return rows if limit is None else subset(rows, limit, ["source", "has_panel"])


def subset(rows: pd.DataFrame, n: int, by: list[str], seed: int = 0) -> pd.DataFrame:
    """``n`` rows with (as near as possible) equal numbers from each group of ``by``."""
    if n >= len(rows):
        return rows
    rng = np.random.default_rng(seed)
    queues = [list(rng.permutation(g.index.to_numpy())) for _, g in rows.groupby(by, sort=True)]
    chosen: list[int] = []
    while len(chosen) < n:
        for q in queues:
            if q and len(chosen) < n:
                chosen.append(int(q.pop()))
    return rows.loc[sorted(chosen)].reset_index(drop=True)


def stitched_rows(manifest: pd.DataFrame) -> pd.DataFrame:
    """All tiles of the fully tiled test GeoTIFFs (``test_full`` plus ``test`` rows in them).

    An image cannot be stitched with tiles missing, so a flagged tile here is an error, not a row to drop.
    """
    rows = manifest[(manifest["split"] == "test_full") | manifest["in_test_full"].astype(bool)]
    if excluded(rows).any():
        raise ValueError(f"flagged tiles in the stitched GeoTIFFs: {rows[excluded(rows)]['sample_id'].tolist()[:3]}")
    return rows.sort_values(["origin_id", "tile_row", "tile_col"]).reset_index(drop=True)


def image_path(dataset: Path, split: str, sample_id: str) -> Path:
    """PNG in the original dataset, WebP (lossless) in the pack made for Modal."""
    base = Path(dataset) / "images" / split
    png = base / f"{sample_id}.png"
    return png if png.exists() else base / f"{sample_id}.webp"


def mask_sha(mask: np.ndarray, valid_w: int, valid_h: int) -> str:
    """Hash of the pixels of a boolean mask and its valid extent; independent of the PNG encoding."""
    return hashlib.sha256(f"{valid_w}x{valid_h}".encode() + np.packbits(mask).tobytes()).hexdigest()[:16]


def truth_hash(records: pd.DataFrame) -> str:
    """Identifies the scored images and every pixel of their ground truth (needs sample_id, source and
    gt_sha from ``mask_sha``), so that arms scored before and after a change of the labels are not compared."""
    lines = sorted(f"{i} {s} {h}" for i, s, h in zip(records["sample_id"], records["source"], records["gt_sha"]))
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16]
