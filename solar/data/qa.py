"""Contact sheets: image with the mask outline, for checking labels by eye."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from solar.data.common import SEED, write_png


def outline(image: np.ndarray, mask: np.ndarray, colour=(255, 0, 0)) -> np.ndarray:
    """Draw a 1 px line just outside the mask, so the panel itself stays visible."""
    m = (mask > 0).astype(np.uint8)
    ring = cv2.dilate(m, np.ones((3, 3), np.uint8)) - m
    out = image.copy()
    out[ring > 0] = colour
    return out


def load(out: Path, split: str, sample_id: str) -> tuple[np.ndarray, np.ndarray]:
    img = cv2.imread(str(out / "images" / split / f"{sample_id}.png"), cv2.IMREAD_COLOR)[:, :, ::-1]
    mask = cv2.imread(str(out / "masks" / split / f"{sample_id}.png"), cv2.IMREAD_UNCHANGED)
    return img, mask


def sheet(out: Path, rows: pd.DataFrame, cols: int = 4) -> np.ndarray:
    cells = []
    for r in rows.itertuples():
        cell = outline(*load(out, r.split, r.sample_id))
        cv2.putText(cell, f"{r.sample_id} n={r.n_instances}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(cell, f"{r.sample_id} n={r.n_instances}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        cells.append(np.pad(cell, ((2, 2), (2, 2), (0, 0)), constant_values=255))
    while len(cells) % cols:
        cells.append(np.zeros_like(cells[0]))
    return np.vstack([np.hstack(cells[i : i + cols]) for i in range(0, len(cells), cols)])


def contact_sheets(out: Path, n_pos: int = 9, n_neg: int = 3) -> None:
    """One sheet per source and split: 9 random positives, then 3 random negatives."""
    df = pd.read_csv(out / "manifest.csv", dtype={"origin_id": str, "region": str})
    for (source, split), g in df.groupby(["source", "split"]):
        parts = [x.sample(min(n, len(x)), random_state=SEED) for x, n in
                 ((g[g.has_panel], n_pos), (g[~g.has_panel], n_neg))]
        write_png(out / "qa" / f"sheet_{source}_{split}.png", sheet(out, pd.concat(parts)))
