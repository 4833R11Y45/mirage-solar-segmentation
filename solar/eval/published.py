"""Predictions under the protocols of published results, so that both can stand in one table.

BDAPPV: positives of the official test split, per provider, on the original 400 px masks. Bradbury: the cities of
the SolarMapper paper. Sources of the published numbers: ``PUBLISHED``.
"""

from __future__ import annotations

import csv
import errno
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from solar.eval import contract, metrics, score
from solar.eval.contract import ContractError
from solar.eval.select import stitched_rows
from solar.tiling import plan_stretch, plan_tiles, stitch

SIDE, BATCH = 400, 8
EXPECTED = {"google": 1935, "ign": 1239}  # test positives in the publications
PREFIX = {"google": "bdg", "ign": "bdi"}
CITIES = ("Fresno", "Modesto", "Stockton")
HF = "huggingface.co/gabrielkasmi/bdappv-models"
PUBLISHED = [
    {"model": "DeepLabV3-ResNet101, trained on Google", "data": "google", "batch_iou": 0.884, "batch_f1": 0.937, "source": f"{HF}, train/README.md"},
    {"model": "DeepLabV3-ResNet101, trained on IGN", "data": "ign", "batch_iou": 0.735, "batch_f1": 0.844, "source": f"{HF}, train/README.md"},
    {"model": "SegFormer-B0, 416 px, trained on IGN", "data": "ign", "batch_iou": 0.7356, "batch_f1": 0.8437, "iou": 0.7445, "f1": 0.8535,
     "instance_f1": 0.8549, "source": f"{HF}, segformer-b0/README.md"},
    {"model": "SolarMapper (different split)", "data": "bradbury_3_cities", "iou": 0.67, "instance_f1": 0.76, "source": "arXiv:1902.10895v1, tables 1 and 2"},
]
NOTES = (
    "The published BDAPPV models were each trained on one provider; mine are trained on both providers and Bradbury.",
    "The published SegFormer-B0 ran at 416 px, DeepLabV3 at 400 px, mine at 512 px. Predictions are brought back to 400 px.",
    "Published thresholds are 0.5; mine are chosen on val.",
    "Batches follow metadata.csv. The batch mean depends on the order, which the publications do not state precisely.",
    "The dataset merges the masks of byte-identical photos. Two test samples are affected; this table uses their original masks.",
    "SolarMapper used two-fold cross-validation over three cities with unpublished folds: a different split, for orientation only.",
    "Bradbury tiles are about half positive by selection; the complete GeoTIFFs have the real share of empty tiles.",
)


class Incomplete(ContractError):
    """Not all images of the published protocol were predicted, so its score does not exist."""


def official_positives(source: Path, provider: str) -> list[str]:
    """Identifiants of the official test split with a mask, in the order of metadata.csv."""
    with (Path(source) / provider / "metadata.csv").open(newline="") as f:
        ids = [r["identifiant"] for r in csv.DictReader(f) if r["split"] == "test" and r["has_mask"] == "True"]
    if len(ids) != EXPECTED[provider] or len(set(ids)) != len(ids):
        raise ContractError(f"{provider}: {len(ids)} official test positives, the publications have {EXPECTED[provider]}")
    return ids


def original_mask(path: Path, attempts: int = 5) -> np.ndarray:
    for attempt in range(1, attempts + 1):
        try:
            data = path.read_bytes()
            break
        except OSError as e:  # reads from a WSL-mounted Windows drive sometimes fail with ENOMEM
            if e.errno != errno.ENOMEM or attempt == attempts:
                raise
            time.sleep(2 * attempt)
    m = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if m is None or m.shape != (SIDE, SIDE):
        raise ContractError(f"{path}: expected a {SIDE}x{SIDE} mask")
    return m > (0 if m.max() <= 1 else 127)


def to_original(mask: np.ndarray) -> np.ndarray:
    """512 -> 400 px by nearest neighbour; undoes the nearest-neighbour enlargement of the dataset exactly."""
    return stitch([mask], plan_stretch(SIDE, SIDE), method="nearest")


def bdappv_records(arm: str, provider: str, source: Path, root: Path, workers: int = 4) -> pd.DataFrame:
    ids = official_positives(source, provider)
    meta = contract.read_meta(arm, "test", root)
    gone = [i for i in ids if f"{PREFIX[provider]}_{i}" not in meta]
    if gone:
        raise Incomplete(f"{arm} has predictions for {len(ids) - len(gone)} of the {len(ids)} official {provider} test photos with panels, and the protocol needs all. "
                         "This is expected with the sample dataset or --limit; otherwise predict the full test split first.")
    folder = contract.arm_dir(arm, root) / "test"

    def one(i: str) -> dict:
        pred = to_original(contract.read_mask(folder / f"{PREFIX[provider]}_{i}.png"))
        return metrics.image_record(original_mask(Path(source) / provider / "test" / "mask" / f"{i}.png"), pred, None, SIDE, SIDE)

    with ThreadPoolExecutor(workers) as pool:
        return pd.DataFrame(list(pool.map(one, ids)))


def pooled(df: pd.DataFrame) -> dict:
    s = df.sum(numeric_only=True)
    p = metrics.pixel_metrics(s)
    return {"iou": p["iou"], "f1": p["f1"], "instance_f1": metrics.detection_metrics(s["cc_tp"], s["cc_n_pred"], s["n_gt"])["f1"],
            "n_gt_instances": int(s["n_gt"])}


def batch_means(df: pd.DataFrame) -> dict:
    """IoU and F1 of each run of 8 images, averaged; the last batch may be smaller."""
    b = df[["tp", "fp", "fn"]].groupby(np.arange(len(df)) // BATCH).sum()
    return {"batch_iou": float((b.tp / (b.tp + b.fp + b.fn)).mean()), "batch_f1": float((2 * b.tp / (2 * b.tp + b.fp + b.fn)).mean())}


def bradbury_rows(manifest: pd.DataFrame, arm: str, dataset: Path, root: Path) -> list[dict]:
    """Selected test tiles, and complete GeoTIFFs with objects matched on the whole image."""
    rows = manifest[(manifest["split"] == "test") & (manifest["source"] == "bradbury") & manifest["city"].isin(CITIES)]
    df = score.score_split(rows, arm, "test", dataset, root)
    out = [{"data": "bradbury_3_cities", "protocol": "test tiles", "n": len(df), **pooled(df)}]
    records, full = [], stitched_rows(manifest)
    for _, g in full[full["city"].isin(CITIES)].groupby("origin_id"):
        plan = plan_tiles(int(g["orig_height"].iloc[0]), int(g["orig_width"].iloc[0]))
        read = lambda base: stitch([contract.read_mask(base / s / f"{i}.png") for s, i in zip(g["split"], g["sample_id"])], plan)  # noqa: E731
        records.append(metrics.image_record(read(Path(dataset) / "masks"), read(contract.arm_dir(arm, root)), None, plan.width, plan.height))
    return out + [{"data": "bradbury_3_cities", "protocol": "complete GeoTIFFs", "n": len(records), **pooled(pd.DataFrame(records))}]


def report(arm: str, manifest: pd.DataFrame, source: Path, dataset: Path, root: Path, bradbury: bool = True) -> list[dict]:
    out = []
    for provider in EXPECTED:
        df = bdappv_records(arm, provider, source, root)
        out.append({"data": provider, "protocol": "official test positives, 400 px", "n": len(df), **batch_means(df), **pooled(df)})
    return [{"model": arm} | r for r in out + (bradbury_rows(manifest, arm, dataset, root) if bradbury else [])]
