"""One mask per photo: merge the labels of byte-identical BDAPPV photos.

Neighbouring installations are sometimes geocoded to one spot, so the same photo appears under
several identifiants, each with its own mask (or none). Every member of such a group gets the
union of the group's masks.
"""

from __future__ import annotations

import io
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from solar.data import bdappv
from solar.data.common import write_atomic, write_png, write_sample
from solar.data.labels import find_instances, yolo_lines
from solar.tiling import TILE, plan_stretch, split_image

MERGED = "mask_merged"  # manifest column; true where the union differs from the sample's own mask


@dataclass
class Update:
    record: dict  # {"manifest": row, "instances": rows}, as write_sample returns
    source: np.ndarray  # the sample's own mask, 512 px
    mask: np.ndarray  # the union

    def paths(self, out: Path) -> tuple[Path, Path]:
        """Mask and YOLO label file."""
        split, sid = self.record["manifest"]["split"], self.record["manifest"]["sample_id"]
        return out / "masks" / split / f"{sid}.png", out / "yolo_seg" / "labels" / split / f"{sid}.txt"


def duplicate_groups(index: pd.DataFrame, splits: dict[str, str]) -> list[tuple[str, list[str]]]:
    """(provider, identifiants) of each photo that occurs more than once, placeholders excluded.

    ``index`` needs provider, identifiant, md5 and no_imagery. Raises if a group spans splits;
    ``bdappv.resolve_splits`` prevents that.
    """
    groups = []
    for (provider, _), g in index[~index["no_imagery"].astype(bool)].groupby(["provider", "md5"]):
        ids = sorted(set(g["identifiant"]))
        if len(ids) < 2:
            continue
        if len({splits[i] for i in ids}) > 1:
            raise ValueError(f"{provider}: identical photo in several splits: {[(i, splits[i]) for i in ids]}")
        groups.append((provider, ids))
    return sorted(groups)


def union(masks: list[np.ndarray]) -> np.ndarray:
    """Pixel-wise union of 0/255 masks."""
    return np.where(np.any([m > 0 for m in masks], axis=0), 255, 0).astype(np.uint8)


def source_masks(index: pd.DataFrame, wanted: set[tuple[str, str]]) -> dict[tuple[str, str], np.ndarray]:
    """(provider, identifiant) -> mask at 512 px as ``bdappv.build_unit`` makes it, read from the parquet files."""
    keys = pd.Series(list(zip(index["provider"], index["identifiant"])), index=index.index)
    out = {}
    for provider, name in sorted(set(zip(*(index.loc[keys.isin(wanted), c] for c in ("provider", "file"))))):
        pf = pq.ParquetFile(bdappv.ROOT / provider / name, buffer_size=1 << 20, pre_buffer=False)
        for batch in pf.iter_batches(batch_size=256, columns=["identifiant", "mask"]):
            for r in batch.to_pylist():
                key = (provider, r["identifiant"])
                if key not in wanted:
                    continue
                if r["mask"] is None or r["mask"]["bytes"] is None:
                    out[key] = np.zeros((TILE, TILE), np.uint8)
                    continue
                arr = np.asarray(Image.open(io.BytesIO(r["mask"]["bytes"])))
                if arr.ndim != 2 or arr.dtype != np.uint8 or not np.isin(arr, (0, 255)).all():
                    raise ValueError(f"{key}: mask is not 0/255 greyscale")
                out[key] = split_image(arr, plan=plan_stretch(*arr.shape), method="nearest")[0][0]
    return out


def plan_updates(index: pd.DataFrame, splits: dict[str, str], rows: dict[str, dict],
                 masks: dict[tuple[str, str], np.ndarray] | None = None) -> tuple[dict[str, Update], dict]:
    """Samples whose mask the union changes, and a summary. Writes nothing.

    ``rows`` maps sample_id to its manifest row; samples not in it are not updated. Run
    ``suspect_negatives`` on the updated rows afterwards. The result depends only on the source masks, not on files built earlier.
    """
    groups = duplicate_groups(index, splits)
    if masks is None:
        masks = source_masks(index, {(p, i) for p, ids in groups for i in ids})
    updates, merged = {}, []
    blank = np.zeros((TILE, TILE, 3), np.uint8)
    for provider, ids in groups:
        own = [masks[provider, i] for i in ids]
        both = union(own)
        if all(np.array_equal(m, both) for m in own):
            continue
        sids = [f"{bdappv.PREFIX[provider]}_{i}" for i in ids]
        merged.append(sids)
        for sid, mask in zip(sids, own):
            if sid not in rows or np.array_equal(mask, both):
                continue
            # Dry run of write_sample: only the records are used, so the image does not matter.
            record = write_sample(None, rows[sid], blank, both)
            record["manifest"][MERGED] = True
            updates[sid] = Update(record, mask, both)
    info = {"groups": len(groups), "groups_with_different_masks": len(merged),
            "samples_changed": len(updates), "merged_groups": merged}
    return updates, info


def suspect_negatives(index: pd.DataFrame, rows: Iterable[tuple[str, str, bool]]) -> set[str]:
    """Sample ids of negatives whose identifiant has a mask file, or panels after merging, at either provider.

    ``rows`` are (sample_id, identifiant, has_panel) of the BDAPPV samples after merging. An empty
    mask file counts as a mask: the label is ambiguous. With ``--sample`` the other provider's
    sample may not be built, so a negative that is suspect only because of a merge can be missed.
    """
    rows = list(rows)
    annotated = set(index.loc[index["has_mask"].astype(bool), "identifiant"])
    annotated |= {identifiant for _, identifiant, has_panel in rows if has_panel}
    return {sid for sid, identifiant, has_panel in rows if not has_panel and identifiant in annotated}


def stale_files(out: Path, updates: dict[str, Update]) -> dict[Path, np.ndarray | str]:
    """Mask and label files on disk that do not have the merged content yet -> that content.

    Raises if a mask on disk is neither the source mask nor the union.
    """
    stale = {}
    for sid, u in updates.items():
        mask_path, label_path = u.paths(out)
        disk = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
        if disk is None or not (np.array_equal(disk, u.source) or np.array_equal(disk, u.mask)):
            raise RuntimeError(f"{sid}: unexpected mask on disk: {mask_path}")
        if not np.array_equal(disk, u.mask):
            stale[mask_path] = u.mask
        label = yolo_lines(find_instances(u.mask)[0], TILE)
        if label_path.read_text() != label:
            stale[label_path] = label
    return stale


def write_files(stale: dict[Path, np.ndarray | str]) -> None:
    for path, content in stale.items():
        (write_atomic if isinstance(content, str) else write_png)(path, content)
