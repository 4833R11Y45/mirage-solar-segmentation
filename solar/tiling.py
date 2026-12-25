"""Cut images into square model inputs and put predictions back. NumPy only.

Two kinds of plan exist, and ``split_image`` / ``stitch`` handle both:

* ``grid``    - non-overlapping tiles with zero padding on the right and bottom.
                ``stitch`` is the exact (bit-identical) inverse of ``split_image``.
* ``stretch`` - the whole image is resized to one tile (BDAPPV, 400 -> 512) and
                resized back. Nearest is lossless for 400 -> 512 -> 400; bicubic and
                bilinear are not, because they resample.

Arrays are (H, W) or (H, W, C). Channel-first model output must be transposed first.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence

import numpy as np

TILE = 512


@dataclass(frozen=True)
class Tile:
    """One tile: grid position, top-left corner in the source, and unpadded extent."""

    index: int
    row: int
    col: int
    y0: int
    x0: int
    valid_h: int
    valid_w: int


@dataclass(frozen=True)
class TilePlan:
    kind: str  # "grid" or "stretch"
    height: int
    width: int
    tile: int
    rows: int
    cols: int
    tiles: tuple[Tile, ...]

    def __len__(self) -> int:
        return len(self.tiles)


def _check_size(height: int, width: int, tile: int) -> None:
    if height < 1 or width < 1 or tile < 1:
        raise ValueError(f"sizes must be positive, got {height}x{width}, tile {tile}")


def plan_tiles(height: int, width: int, tile: int = TILE) -> TilePlan:
    """Row-major grid of non-overlapping tiles covering ``height`` x ``width``."""
    _check_size(height, width, tile)
    rows, cols = -(-height // tile), -(-width // tile)
    tiles = tuple(
        Tile(
            index=r * cols + c,
            row=r,
            col=c,
            y0=r * tile,
            x0=c * tile,
            valid_h=min(tile, height - r * tile),
            valid_w=min(tile, width - c * tile),
        )
        for r in range(rows)
        for c in range(cols)
    )
    return TilePlan("grid", height, width, tile, rows, cols, tiles)


def plan_stretch(height: int, width: int, tile: int = TILE) -> TilePlan:
    """Plan that resizes the whole image to a single tile (aspect ratio not kept)."""
    _check_size(height, width, tile)
    only = Tile(index=0, row=0, col=0, y0=0, x0=0, valid_h=tile, valid_w=tile)
    return TilePlan("stretch", height, width, tile, 1, 1, (only,))


def extract_tile(array: np.ndarray, plan: TilePlan, t: Tile) -> np.ndarray:
    """One zero-padded tile of a grid plan."""
    out = np.zeros((plan.tile, plan.tile) + array.shape[2:], dtype=array.dtype)
    out[: t.valid_h, : t.valid_w] = array[t.y0 : t.y0 + t.valid_h, t.x0 : t.x0 + t.valid_w]
    return out


def split_image(
    array: np.ndarray,
    tile: int = TILE,
    plan: TilePlan | None = None,
    method: str = "bicubic",
) -> tuple[np.ndarray, TilePlan]:
    """Return ``(tiles, plan)`` with tiles stacked as (N, tile, tile[, C]).

    ``plan`` defaults to the grid plan. ``method`` applies to stretch plans only.
    """
    array = np.asarray(array)
    if array.ndim not in (2, 3):
        raise ValueError(f"expected (H, W) or (H, W, C), got shape {array.shape}")
    if plan is None:
        plan = plan_tiles(*array.shape[:2], tile)
    if array.shape[:2] != (plan.height, plan.width):
        raise ValueError(f"array is {array.shape[:2]}, plan is for {(plan.height, plan.width)}")
    if plan.kind == "stretch":
        return resize(array, plan.tile, plan.tile, method)[None], plan
    return np.stack([extract_tile(array, plan, t) for t in plan.tiles]), plan


def stitch(
    tiles: np.ndarray | Sequence[np.ndarray],
    plan: TilePlan,
    method: str = "nearest",
) -> np.ndarray:
    """Rebuild the ``plan.height`` x ``plan.width`` array from tiles in plan order.

    Works for images, masks and probability maps; the dtype is kept and padding is
    dropped. ``method`` applies to stretch plans only.
    """
    if len(tiles) != len(plan):
        raise ValueError(f"plan has {len(plan)} tiles, got {len(tiles)}")
    first = np.asarray(tiles[0])
    for i in range(len(tiles)):
        t = np.asarray(tiles[i])
        if t.ndim not in (2, 3) or t.shape[:2] != (plan.tile, plan.tile):
            raise ValueError(f"tile {i} has shape {t.shape}, expected ({plan.tile}, {plan.tile}[, C])")
        if t.shape != first.shape or t.dtype != first.dtype:
            raise ValueError(f"tile {i} is {t.shape} {t.dtype}, tile 0 is {first.shape} {first.dtype}")
    if plan.kind == "stretch":
        return resize(first, plan.height, plan.width, method)
    out = np.empty((plan.height, plan.width) + first.shape[2:], dtype=first.dtype)
    for t in plan.tiles:
        out[t.y0 : t.y0 + t.valid_h, t.x0 : t.x0 + t.valid_w] = tiles[t.index][: t.valid_h, : t.valid_w]
    return out


# --- resizing (pixel centres at i + 0.5, edge pixels replicated, no antialiasing) ---


@lru_cache(maxsize=32)
def _nearest_index(src: int, dst: int) -> np.ndarray:
    # Integer arithmetic for floor((i + 0.5) * src / dst).
    return ((2 * np.arange(dst) + 1) * src) // (2 * dst)


@lru_cache(maxsize=32)
def _weights(src: int, dst: int, method: str) -> np.ndarray:
    pos = (np.arange(dst) + 0.5) * src / dst - 0.5
    base = np.floor(pos).astype(int)
    w = np.zeros((dst, src), dtype=np.float32)
    offsets = (0, 1) if method == "bilinear" else (-1, 0, 1, 2)
    for k in offsets:
        d = np.abs(pos - (base + k))
        if method == "bilinear":
            v = 1.0 - d
        else:  # Keys cubic, a = -0.5 (the kernel Pillow uses)
            v = np.where(d <= 1, 1.5 * d**3 - 2.5 * d**2 + 1, -0.5 * d**3 + 2.5 * d**2 - 4 * d + 2)
        np.add.at(w, (np.arange(dst), np.clip(base + k, 0, src - 1)), v)
    return w


def resize(array: np.ndarray, height: int, width: int, method: str = "bicubic") -> np.ndarray:
    """Resize (H, W[, C]) with "nearest", "bilinear" or "bicubic". Keeps the dtype."""
    array = np.asarray(array)
    h, w = array.shape[:2]
    if (h, w) == (height, width):
        return array.copy()
    if method == "nearest":
        return array[_nearest_index(h, height)[:, None], _nearest_index(w, width)[None, :]]
    if method not in ("bilinear", "bicubic"):
        raise ValueError(f"unknown method {method!r}")
    x = array.astype(np.float32)
    flat = x.reshape(h, w, -1)
    flat = np.einsum("ij,jkc->ikc", _weights(h, height, method), flat, optimize=True)
    flat = np.einsum("ij,kjc->kic", _weights(w, width, method), flat, optimize=True)
    out = flat.reshape((height, width) + array.shape[2:])
    if np.issubdtype(array.dtype, np.integer):
        info = np.iinfo(array.dtype)
        return np.clip(np.rint(out), info.min, info.max).astype(array.dtype)
    return out.astype(array.dtype)
