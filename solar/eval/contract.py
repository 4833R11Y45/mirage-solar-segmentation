"""The prediction contract: the only thing the harness reads about a model.

    <root>/preds/<arm>/arm.json
    <root>/preds/<arm>/<split>/<sample_id>.png        512x512 uint8, 0/255 semantic mask
    <root>/preds/<arm>/<split>/<sample_id>.inst.png   optional 512x512 uint16, 0 = background, k = instance k
    <root>/preds/<arm>/<split>/meta.jsonl             one JSON object per sample

``.inst.png`` exists exactly when the sample's meta line lists instances, and every label in it is the ``k``
of a listed instance. If it is absent, instances are the connected components of the semantic mask.

arm.json: ``file_bytes``, ``parameters`` (comparison table) and ``predictor`` (benchmarks) are required for a
complete report. ``weights_sha256``, ``thresholds.score`` and ``predictions`` tie predictions to their settings.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np

from solar.eval.select import WORK
from solar.tiling import TILE


class ContractError(RuntimeError):
    pass


def arm_dir(arm: str, root: Path = WORK) -> Path:
    return Path(root) / "preds" / arm


def read_arm(arm: str, root: Path = WORK) -> dict:
    path = arm_dir(arm, root) / "arm.json"
    if not path.exists():
        raise ContractError(f"missing {path}")
    return json.loads(path.read_text())


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def update_arm(arm: str, root: Path = WORK, **fields) -> dict:
    """Merge fields into arm.json; ``thresholds`` and ``predictions`` are merged key by key."""
    path = arm_dir(arm, root) / "arm.json"
    old = json.loads(path.read_text()) if path.exists() else {"arm": arm}
    merged = {k: old.get(k, {}) | fields.pop(k, {}) for k in ("thresholds", "predictions")}
    new = old | fields | {k: v for k, v in merged.items() if v}
    write_json(path, new)
    return new


def file_sha256(path: Path) -> str:
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def settings_of(info: dict) -> dict:
    """What a prediction set depends on: the weights and the score threshold."""
    return {"weights_sha256": info.get("weights_sha256"), "score": info.get("thresholds", {}).get("score")}


def check_settings(info: dict, splits: list[str]) -> str:
    """Refuse prediction sets made with other weights or another score threshold than arm.json has now.

    ``predictions`` in arm.json holds the settings per split. An arm without a score threshold and without
    that record is accepted and reported as "not recorded".
    """
    made = info.get("predictions", {})
    if not made and settings_of(info)["score"] is None:
        return "not recorded"
    for split in splits:
        record = {k: made.get(split, {}).get(k) for k in ("weights_sha256", "score")}
        if split not in made or record != settings_of(info):
            raise ContractError(f"{split} predictions were made with {record if split in made else 'unknown settings'}, "
                                f"arm.json now has {settings_of(info)}; predict {split} again")
    return "recorded"


def predictions_hash(arm: str, split: str, sample_ids, root: Path = WORK) -> str:
    """Hash of the mask files of a prediction set."""
    directory, h = arm_dir(arm, root) / split, hashlib.sha256()
    for sid in sorted(sample_ids):
        path = directory / f"{sid}.png"
        if not path.exists():
            raise ContractError(f"missing {path}")
        h.update(sid.encode() + hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()[:16]


class Writer:
    """Writes one split of one arm. ``meta.jsonl`` appears only when the split is complete."""

    def __init__(self, arm: str, split: str, root: Path = WORK):
        self.dir = arm_dir(arm, root) / split
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "meta.jsonl").unlink(missing_ok=True)
        self.lines: list[str] = []

    def write(self, sample_id: str, mask: np.ndarray, latency_ms: float, inst: np.ndarray | None = None,
              instances: list[dict] | None = None, extra: dict | None = None) -> None:
        mask = np.where(np.asarray(mask) > 0, 255, 0).astype(np.uint8)
        _imwrite(self.dir / f"{sample_id}.png", mask)
        inst_path = self.dir / f"{sample_id}.inst.png"
        if inst is not None and not instances:
            if np.any(inst):
                raise ContractError(f"{sample_id}: instance map without instances")
            inst = None
        if inst is None:
            inst_path.unlink(missing_ok=True)
        else:
            _imwrite(inst_path, np.asarray(inst).astype(np.uint16))
        record = {"sample_id": sample_id, "latency_ms": round(float(latency_ms), 3)}
        if instances is not None:
            record["instances"] = instances
        self.lines.append(json.dumps(record | {"extra": extra or {}}))

    def close(self) -> None:
        tmp = self.dir / "meta.jsonl.tmp"
        tmp.write_text("\n".join(self.lines) + "\n")
        os.replace(tmp, self.dir / "meta.jsonl")


def _imwrite(path: Path, array: np.ndarray) -> None:
    if array.shape != (TILE, TILE):
        raise ContractError(f"{path.name}: shape {array.shape}")
    if not cv2.imwrite(str(path), array, [cv2.IMWRITE_PNG_COMPRESSION, 1]):
        raise OSError(f"cannot write {path}")


def read_meta(arm: str, split: str, root: Path = WORK) -> dict[str, dict]:
    path = arm_dir(arm, root) / split / "meta.jsonl"
    if not path.exists():
        raise ContractError(f"missing {path}")
    out: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec["sample_id"] in out:
                raise ContractError(f"{path}: duplicate sample_id {rec['sample_id']}")
            out[rec["sample_id"]] = rec
    return out


def read_mask(path: Path) -> np.ndarray:
    """Boolean mask from a 0/255 PNG; anything else is an error."""
    m = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise ContractError(f"missing or unreadable {path}")
    if m.shape != (TILE, TILE) or m.dtype != np.uint8:
        raise ContractError(f"{path}: expected {TILE}x{TILE} uint8, got {m.shape} {m.dtype}")
    if not ((m == 0) | (m == 255)).all():
        raise ContractError(f"{path}: values other than 0 and 255")
    return m > 0


def read_prediction(directory: Path, sample_id: str, meta: dict) -> tuple[np.ndarray, np.ndarray | None]:
    """(semantic mask, instance label map or None)."""
    mask = read_mask(directory / f"{sample_id}.png")
    path = directory / f"{sample_id}.inst.png"
    if not path.exists():
        if meta.get("instances"):
            raise ContractError(f"{sample_id}: meta lists instances but {path.name} is missing")
        return mask, None
    inst = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if inst is None or inst.shape != (TILE, TILE) or inst.dtype != np.uint16:
        raise ContractError(f"{path}: expected {TILE}x{TILE} uint16")
    if not meta.get("instances"):
        raise ContractError(f"{path} exists but meta lists no instances (left over from an earlier run?)")
    unknown = set(np.flatnonzero(np.bincount(inst.ravel()))) - {0} - {i.get("k") for i in meta["instances"]}
    if unknown:
        raise ContractError(f"{path}: labels {sorted(int(k) for k in unknown)[:3]} are not in meta")
    return mask, inst
