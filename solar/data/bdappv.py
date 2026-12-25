"""BDAPPV (France/Belgium rooftop crops): parquet -> 512 px samples."""

from __future__ import annotations

import hashlib
import io
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from solar.data.common import write_sample
from solar.eval.select import RAW
from solar.tiling import TILE, plan_stretch, split_image

ROOT = RAW / "BDAPPV"
PROVIDERS = ("google", "ign")
PREFIX = {"google": "bdg", "ign": "bdi"}
SPLIT_NAMES = {"train": "train", "val": "val", "test": "test"}


def parquet_files(provider: str) -> list[Path]:
    return sorted((ROOT / provider).glob("*.parquet"))


def load_index() -> pd.DataFrame:
    """Metadata of every row in both providers, without image bytes."""
    parts = []
    for provider in PROVIDERS:
        for f in parquet_files(provider):
            df = pq.read_table(f, columns=["identifiant", "split", "has_mask", "departement", "city"]).to_pandas()
            parts.append(df.assign(provider=provider, file=f.name))
    return pd.concat(parts, ignore_index=True)


def scan_file(provider: str, name: str) -> dict[str, list]:
    """identifiant -> [md5 of the image file, whether it is a "no imagery" placeholder]."""
    out = {}
    pf = pq.ParquetFile(ROOT / provider / name, buffer_size=1 << 20, pre_buffer=False)
    for batch in pf.iter_batches(batch_size=64, columns=["identifiant", "image"]):
        for r in batch.to_pylist():
            raw = r["image"]["bytes"]
            rgb = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")).astype(np.uint32)
            colours = (rgb[..., 0] << 16 | rgb[..., 1] << 8 | rgb[..., 2]).ravel()
            # Placeholders are at least 98% one colour; the next image measured was at 28%.
            blank = np.unique(colours, return_counts=True)[1].max() > 0.9 * colours.size
            out[r["identifiant"]] = [hashlib.md5(raw).hexdigest(), bool(blank)]
    return out


def resolve_splits(index: pd.DataFrame) -> tuple[dict[str, str], dict]:
    """One split per identifiant.

    An identifiant with two splits goes to test. So do identifiants in different splits
    that share a byte-identical photo (different installations geocoded to one spot).
    ``index`` needs the columns of ``load_index`` plus ``md5`` and ``no_imagery``.
    """
    unknown = set(index["split"]) - set(SPLIT_NAMES)
    if unknown:
        raise ValueError(f"unexpected split names {unknown}")
    dup = int(index.duplicated(["provider", "identifiant"]).sum())
    per_id = index.groupby("identifiant")["split"].agg(lambda s: sorted(set(s)))
    conflicts = sorted(per_id.index[per_id.str.len() > 1])
    splits = {k: ("test" if len(v) > 1 else SPLIT_NAMES[v[0]]) for k, v in per_id.items()}
    photos = index[~index["no_imagery"]].groupby("md5")["identifiant"].agg(lambda s: sorted(set(s)))
    photos = photos[photos.str.len() > 1]
    moved: dict[str, str] = {}
    changed = True
    while changed:  # moving one identifiant can create a new conflict through its other photo
        changed = False
        for group in photos:
            if len({splits[i] for i in group}) > 1:
                for i in group:
                    if splits[i] != "test":
                        moved[i] = splits[i]
                        splits[i] = "test"
                        changed = True
    by_file = {
        f"{p}/{f}": sorted(set(g)) for (p, f), g in index.groupby(["provider", "file"])["split"]
    }
    ids = {p: set(index.loc[index.provider == p, "identifiant"]) for p in PROVIDERS}
    info = {
        "conflicting_identifiants": conflicts,
        "moved_to_test_for_identical_photo": dict(sorted(moved.items())),
        "identical_photo_groups": len(photos),
        "no_imagery_images": index.groupby(["provider", "split"])["no_imagery"].sum().unstack().to_dict("index"),
        "duplicate_rows_within_provider": dup,
        "identifiants_google": len(ids["google"]),
        "identifiants_ign": len(ids["ign"]),
        "identifiants_in_both": len(ids["google"] & ids["ign"]),
        "split_values_per_file": by_file,
    }
    return splits, info


def units() -> list[tuple[str, str, int]]:
    """Work units: (provider, file name, row group)."""
    return [
        (p, f.name, g)
        for p in PROVIDERS
        for f in parquet_files(p)
        for g in range(pq.ParquetFile(f).num_row_groups)
    ]


def _text(value) -> str:
    return "" if value is None or value != value else str(value)


def build_unit(unit: tuple[str, str, int], splits: dict[str, str], no_imagery: list[str], out: Path | None, limit: int | None) -> dict:
    provider, name, group = unit
    placeholders = set(no_imagery)
    records = []
    stats: Counter = Counter()
    alpha_min = 255
    alpha_ids: list[str] = []
    pf = pq.ParquetFile(ROOT / provider / name, buffer_size=1 << 20, pre_buffer=False)
    columns = ["identifiant", "image", "mask", "has_mask", "split", "departement", "city"]
    for batch in pf.iter_batches(batch_size=32, row_groups=[group], columns=columns):
        for r in batch.to_pylist():
            if limit is not None and len(records) >= limit:
                break
            sid = r["identifiant"]
            raw = r["image"]["bytes"]
            img = Image.open(io.BytesIO(raw))
            stats[f"image_{img.format}_{img.mode}_{img.size[0]}x{img.size[1]}"] += 1
            if img.mode == "RGBA":
                a = np.asarray(img)[:, :, 3]
                alpha_min = min(alpha_min, int(a.min()))
                if a.min() < 255:
                    alpha_ids.append(sid)
                    img = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img)
            elif img.mode == "P" and "transparency" not in img.info:
                pass  # every Google crop is a 256-colour palette PNG; convert("RGB") is exact
            elif img.mode != "RGB":
                raise ValueError(f"{provider}/{sid}: unexpected image mode {img.mode}")
            rgb = np.asarray(img.convert("RGB"))
            h, w = rgb.shape[:2]
            has_bytes = r["mask"] is not None and r["mask"]["bytes"] is not None
            if has_bytes != bool(r["has_mask"]):
                stats["has_mask_flag_disagrees"] += 1
            if has_bytes:
                m = Image.open(io.BytesIO(r["mask"]["bytes"]))
                arr = np.asarray(m)
                stats[f"mask_{m.format}_{m.mode}_{m.size[0]}x{m.size[1]}"] += 1
                if arr.ndim == 3:
                    if not (arr[..., :3] == arr[..., :1]).all():
                        raise ValueError(f"{provider}/{sid}: mask is not grey")
                    arr = arr[..., 0]
                values = np.unique(arr).astype(int).tolist()
                stats["mask_values_" + (",".join(map(str, values)) if len(values) <= 4 else "many")] += 1
                # Two-valued masks: anything above half of the format's maximum is panel.
                raw_mask = arr if arr.dtype == bool or max(values) <= 1 else arr > 127
                mask = np.where(raw_mask, 255, 0).astype(np.uint8)
                if mask.shape != (h, w):
                    raise ValueError(f"{provider}/{sid}: mask {mask.shape} vs image {(h, w)}")
                if not mask.any():
                    stats["mask_file_present_but_empty"] += 1
            else:
                mask = np.zeros((h, w), np.uint8)
            plan = plan_stretch(h, w)
            image512 = split_image(rgb, plan=plan, method="bicubic")[0][0]
            mask512 = split_image(mask, plan=plan, method="nearest")[0][0]
            row = {
                "sample_id": f"{PREFIX[provider]}_{sid}", "split": splits[sid], "source": f"bdappv_{provider}",
                "origin_id": sid, "city": _text(r["city"]), "region": _text(r["departement"]),
                "no_imagery": sid in placeholders, "in_test_full": False, "tile_row": "", "tile_col": "", "x0": "", "y0": "",
                "orig_width": w, "orig_height": h, "valid_w": TILE, "valid_h": TILE,
            }
            rec = write_sample(out, row, image512, mask512)
            records.append(rec)
    return {"records": records, "stats": dict(stats), "alpha_min": alpha_min, "alpha_ids": alpha_ids}
