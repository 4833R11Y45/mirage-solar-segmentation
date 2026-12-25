"""Build the unified solar512 dataset. Safe to interrupt and rerun; see README.md."""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one thread per worker process

import argparse
import ctypes
import errno
import hashlib
import json
import logging
import multiprocessing as mp
import signal
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.data import bdappv, bradbury, qa, reconcile  # noqa: E402
from solar.eval.select import DATASET  # noqa: E402
from solar.data.common import (  # noqa: E402
    INSTANCE_COLUMNS, MANIFEST_COLUMNS, PROJECT, SEED, SPLITS, make_dirs, write_atomic, write_json,
)

SAMPLE_ROWS = 80  # BDAPPV rows per provider and split with --sample

log = logging.getLogger("solar512")
COMMON = ["solar/tiling.py", "solar/data/labels.py", "solar/data/common.py"]
CODE = {
    "bradbury_scan": ["solar/tiling.py", "solar/data/bradbury.py"],
    "bradbury": COMMON + ["solar/data/bradbury.py"],
    "bdappv_scan": ["solar/data/bdappv.py"],
    "bdappv": COMMON + ["solar/data/bdappv.py"],
}


def code_hash(stage: str) -> str:
    """Changes whenever code that determines the stage's output changes."""
    h = hashlib.sha256()
    for rel in CODE[stage]:
        h.update((PROJECT / rel).read_bytes())
    return h.hexdigest()[:16]


def run_units(stage: str, out: Path, tasks: dict[str, tuple], workers: int, dry: bool = False) -> dict[str, dict]:
    """Run ``fn(*args)`` per task, storing each result as JSON; finished tasks are skipped.

    The JSON is written after all files of the unit, so an interrupted unit is redone.
    A unit is also redone if its inputs or the code changed, or one of its files is gone.
    """
    state = out / "_state" / stage
    state.mkdir(parents=True, exist_ok=True)
    code = code_hash(stage)
    results, todo = {}, {}
    for key, (fn, *args) in tasks.items():
        stamp = hashlib.sha256(json.dumps([code, repr(args)]).encode()).hexdigest()
        path = state / f"{key}.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["stamp"] == stamp and (dry or files_exist(out, saved["result"])):
                results[key] = saved["result"]
                continue
        todo[key] = (fn, args, path, stamp)
    log.info("%s: %d units done already, %d to run", stage, len(results), len(todo))
    # "spawn" keeps workers small and avoids forking OpenCV/Arrow threads.
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"), initializer=init_worker) as pool:
        futures = {pool.submit(with_retry, fn, *args): key for key, (fn, args, _, _) in todo.items()}
        for n, fut in enumerate(as_completed(futures), 1):
            key = futures[fut]
            result = json.loads(json.dumps(fut.result()))
            write_atomic(todo[key][2], json.dumps({"stamp": todo[key][3], "result": result}))
            results[key] = result
            if n % 20 == 0 or n == len(todo):
                log.info("%s: %d/%d", stage, n, len(todo))
    return {k: results[k] for k in tasks}


def init_worker() -> None:
    """One OpenCV thread, and have the kernel stop this worker if the main process dies."""
    cv2.setNumThreads(1)
    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG, Linux only


def with_retry(fn, *args, attempts: int = 5):
    """Reads from a WSL-mounted Windows drive sometimes fail with ENOMEM; the unit is simply redone."""
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args)
        except OSError as e:
            if e.errno != errno.ENOMEM or attempt == attempts:
                raise
            time.sleep(5 * attempt)


def files_exist(out: Path, result: dict) -> bool:
    for rec in result.get("records", []):
        split, sid = rec["manifest"]["split"], rec["manifest"]["sample_id"]
        paths = [out / "images" / split / f"{sid}.png", out / "masks" / split / f"{sid}.png"]
        if split != "test_full":
            paths += [out / "yolo_seg/images" / split / f"{sid}.png", out / "yolo_seg/labels" / split / f"{sid}.txt"]
        if not all(p.exists() for p in paths):
            return False
    return True


def scan_bdappv(out: Path, workers: int) -> pd.DataFrame:
    """``bdappv.load_index`` plus md5 and no_imagery of every photo."""
    index = bdappv.load_index()
    files = sorted(set(zip(index["provider"], index["file"])))
    scans = run_units("bdappv_scan", out, {f"{p}-{Path(f).stem}": (bdappv.scan_file, p, f) for p, f in files}, workers)
    seen = {(k.split("-")[0], i): v for k, found in scans.items() for i, v in found.items()}
    found = [seen[key] for key in zip(index["provider"], index["identifiant"])]
    return index.assign(md5=[f[0] for f in found], no_imagery=[f[1] for f in found])


def build_bdappv(out: Path, workers: int, mode: str) -> tuple[list[dict], dict]:
    index = scan_bdappv(out, workers)
    splits, info = bdappv.resolve_splits(index)
    log.info("BDAPPV: %d rows, %d split conflicts, %d identifiants moved to test", len(index),
             len(info["conflicting_identifiants"]), len(info["moved_to_test_for_identical_photo"]))
    by_file = {k: dict(sorted((i, splits[i]) for i in g["identifiant"]))
               for k, g in index.groupby(["provider", "file"])}
    blank = {k: sorted(g.loc[g["no_imagery"], "identifiant"]) for k, g in index.groupby(["provider", "file"])}
    units, limit = bdappv.units(), None
    if mode == "sample":  # the first rows of the first file of each provider and split
        first = {(p, f.split("-")[0]): f for p, f, _ in reversed(units)}
        units, limit = [(p, f, 0) for (p, _), f in sorted(first.items())], SAMPLE_ROWS
    target = None if mode == "dry-run" else out
    tasks = {
        f"{p}-{Path(f).stem}-g{g:03d}": (bdappv.build_unit, (p, f, g), by_file[p, f], blank[p, f], target, limit)
        for p, f, g in units
    }
    results = run_units("bdappv", out, tasks, workers, target is None)
    records = [r for u in results.values() for r in u["records"]]
    if mode != "sample" and len(records) != len(index):
        raise RuntimeError(f"built {len(records)} samples from {len(index)} parquet rows")

    for p in bdappv.PROVIDERS:
        units = [u for k, u in results.items() if k.startswith(p)]
        info[p] = {
            "raw_stats": dict(sorted(sum((Counter(u["stats"]) for u in units), Counter()).items())),
            "alpha_min": min(u["alpha_min"] for u in units),
            "non_opaque_images": sum(len(u["alpha_ids"]) for u in units),
        }
    pos = {p: set(index.loc[(index.provider == p) & index.has_mask, "identifiant"]) for p in bdappv.PROVIDERS}
    ign_all = set(index.loc[index.provider == "ign", "identifiant"])
    info["mask_in_google_but_not_ign"] = len((pos["google"] & ign_all) - pos["ign"])
    info["mask_in_ign_but_not_google"] = len(pos["ign"] - pos["google"])

    # Always recomputed from the source masks: the cached units hold the masks before merging.
    rows = {r["manifest"]["sample_id"]: r["manifest"] for r in records}
    updates, info["identical_photo_masks"] = with_retry(reconcile.plan_updates, index, splits, rows)
    if target is not None:
        reconcile.write_files(reconcile.stale_files(target, updates))
    records = [updates[sid].record if (sid := r["manifest"]["sample_id"]) in updates else r for r in records]
    manifests = [r["manifest"] for r in records]
    suspect = reconcile.suspect_negatives(index, ((m["sample_id"], m["origin_id"], m["has_panel"]) for m in manifests))
    for m in manifests:
        m["suspect_negative"] = m["sample_id"] in suspect
    log.info("BDAPPV: merged masks of %d identical photos, %d samples changed",
             info["identical_photo_masks"]["groups_with_different_masks"], len(updates))
    return records, info


def build_bradbury(out: Path, workers: int, mode: str) -> tuple[list[dict], dict]:
    images = bradbury.list_images()
    polys, missing = bradbury.load_polygons()
    unknown = sorted(set(polys) - set(images))
    if unknown:
        raise RuntimeError(f"annotated images not on disk: {unknown[:5]}")
    scans = run_units("bradbury_scan", out, {n: (bradbury.scan_image, n, c) for n, c in images.items()}, workers)
    splits = bradbury.split_images(scans)
    chosen, full = bradbury.select_tiles(scans, splits)
    if mode == "sample":  # one GeoTIFF per split; the test one is a complete test_full image
        full = full[:1]
        keep = [next(n for n in chosen if splits[n] == s and len(chosen[n]) >= 10) for s in ("train", "val")] + full
        chosen = {n: chosen[n] for n in sorted(keep)}
    target = None if mode == "dry-run" else out
    tasks = {n: (bradbury.build_image, n, images[n], tiles, n in full, target) for n, tiles in chosen.items()}
    results = run_units("bradbury", out, tasks, workers, target is None)
    records = [r for u in results.values() for r in u["records"]]

    per_split = defaultdict(lambda: defaultdict(Counter))
    for n, s in scans.items():
        c = per_split[splits[n]][s["city"]]
        c["geotiffs"] += 1
        c["with_polygons"] += s["n_polygons"] > 0
        c["polygons"] += s["n_polygons"]
    info = {
        "geotiffs": len(images),
        "image_sizes": dict(Counter(f"{s['city']} {s['height']}x{s['width']} (HxW)" for s in scans.values())),
        "geotiffs_per_split": {k: {c: dict(v) for c, v in d.items()} for k, d in per_split.items()},
        "test_full_images": full,
        "annotations_without_vertices": missing,
        "polygons": sum(len(v) for v in polys.values()),
        "polygons_without_any_pixel": sorted(i for s in scans.values() for i in s["polygons_without_pixels"]),
        "tiles_total": sum(len(s["panel"]) for s in scans.values()),
        "tiles_with_panel": sum(px > 0 for s in scans.values() for px in s["panel"]),
        "blank_tiles": sum(b for s in scans.values() for b in s["blank"]),
        "geotiffs_over_1pct_black": {n: round(s["black_fraction"], 4) for n, s in scans.items()
                                     if s["black_fraction"] > 0.01},
    }
    write_json(out / "_state" / "bradbury_splits.json", splits)
    return records, info


def summarise(manifest: pd.DataFrame, instances: pd.DataFrame) -> dict:
    """The parts of summary.json that follow from the two tables."""
    m = instances.merge(manifest[["sample_id", "source", "split"]], on="sample_id")
    counts = {}
    for (source, split), g in manifest.groupby(["source", "split"]):
        inst = m[(m.source == source) & (m.split == split)]
        counts.setdefault(source, {})[split] = {
            "samples": len(g), "positive": int(g.has_panel.sum()), "negative": int((~g.has_panel).sum()),
            "suspect_negative": int(g.suspect_negative.sum()),
            "no_imagery": int(g.no_imagery.sum()), "mask_merged": int(g.mask_merged.sum()), "instances": len(inst), "tiny_components_dropped": int(g.n_tiny_dropped.sum()),
            "instances_without_yolo_polygon": int((~inst.in_yolo).sum()),
            "positive_without_instance": int((g.has_panel & (g.n_instances == 0)).sum()),
            "origins": g.origin_id.nunique(),
        }
    sizes = {}
    for source, g in m[m.split != "test_full"].groupby("source"):
        w, h = g.x1 - g.x0, g.y1 - g.y0
        sizes[source] = {
            name: {f"p{q}": round(float(np.percentile(v, q)), 1) for q in (5, 25, 50, 75, 95)}
            for name, v in {"area_px": g.area_px, "bbox_long_side": np.maximum(w, h),
                            "bbox_short_side": np.minimum(w, h)}.items()
        }
        sizes[source]["instances_with_holes"] = int((g.hole_px > 0).sum())
        sizes[source]["hole_pixels_over_panel_pixels"] = round(float(g.hole_px.sum() / g.area_px.sum()), 5)
    return {"counts": counts, "instance_sizes_512px": sizes}


def finalise(out: Path, records: list[dict], info: dict) -> pd.DataFrame:
    order = {s: i for i, s in enumerate(SPLITS)}
    records = sorted(records, key=lambda r: (order[r["manifest"]["split"]], r["manifest"]["sample_id"]))
    manifest = pd.DataFrame([r["manifest"] for r in records], columns=MANIFEST_COLUMNS + [reconcile.MERGED])
    instances = pd.DataFrame([i for r in records for i in r["instances"]], columns=INSTANCE_COLUMNS)
    for column in ("suspect_negative", "no_imagery", reconcile.MERGED):  # not applicable to Bradbury
        manifest[column] = manifest[column].eq(True)
    if manifest["sample_id"].duplicated().any():
        raise RuntimeError("duplicate sample ids")
    write_atomic(out / "manifest.csv", manifest.to_csv(index=False))
    write_atomic(out / "instances.csv", instances.to_csv(index=False))
    remove_orphans(out, manifest)

    for old in (out / "splits").glob("*.txt"):
        old.unlink()
    for (source, split), g in manifest.groupby(["source", "split"]):
        write_atomic(out / "splits" / f"{source}_{split}.txt", "\n".join(sorted(set(g["origin_id"]))) + "\n")
    # Every Bradbury GeoTIFF belongs to a split, including any that contributed no tile.
    full_split = json.loads((out / "_state" / "bradbury_splits.json").read_text())
    for split in ("train", "val", "test"):
        names = sorted(n for n, s in full_split.items() if s == split)
        write_atomic(out / "splits" / f"bradbury_{split}.txt", "\n".join(names) + "\n")
    write_atomic(out / "splits" / "bradbury_test_full.txt", "\n".join(info["bradbury"]["test_full_images"]) + "\n")
    write_atomic(
        out / "yolo_seg" / "data.yaml",
        f"path: {(out / 'yolo_seg').resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: solar_panel\n",
    )

    write_json(out / "splits" / "summary.json", {"seed": SEED, **summarise(manifest, instances), **info})
    return manifest


def remove_orphans(out: Path, manifest: pd.DataFrame) -> None:
    """Delete generated files that an older run wrote and this manifest does not list."""
    removed = 0
    for split, g in [(s, manifest[manifest.split == s]) for s in SPLITS]:
        ids = set(g["sample_id"])
        for folder in ("images", "masks", "yolo_seg/images", "yolo_seg/labels"):
            d = out / folder / split
            if not d.is_dir():
                continue
            for p in d.iterdir():
                if p.name[:4] in ("bdg_", "bdi_", "brb_") and p.name.rsplit(".", 1)[0] not in ids:
                    p.unlink()
                    removed += 1
    if removed:
        log.info("removed %d stale files from an earlier run", removed)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=DATASET, help="default: solar512/ in the work folder")
    ap.add_argument("--workers", type=int, default=8, help="processes for BDAPPV")
    ap.add_argument("--tiff-workers", type=int, default=4, help="processes for Bradbury (about 0.5 GB each)")
    ap.add_argument("--only", choices=("bdappv", "bradbury"),
                    help="build one source and stop before the manifest is written")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--sample", action="store_const", dest="mode", const="sample", default="full",
                       help="about 480 BDAPPV crops and 3 GeoTIFFs, for testing the pipeline")
    group.add_argument("--dry-run", action="store_const", dest="mode", const="dry-run",
                       help="compute the full manifest and summary but write no images")
    ap.add_argument("--skip-qa", action="store_true", help="do not render QA contact sheets")
    args = ap.parse_args()
    out = args.out.expanduser().resolve()
    make_dirs(out)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(out / "build.log")],
    )
    records, info = [], {"mode": args.mode}
    if args.only != "bdappv":
        r, info["bradbury"] = build_bradbury(out, args.tiff_workers, args.mode)
        records += r
    if args.only != "bradbury":
        r, info["bdappv"] = build_bdappv(out, args.workers, args.mode)
        records += r
    if args.only:
        log.info("%s done; run without --only to write the manifest", args.only)
        return
    manifest = finalise(out, records, info)
    log.info("manifest: %d samples", len(manifest))
    if not args.skip_qa and args.mode != "dry-run":
        qa.contact_sheets(out)
    log.info("done")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    main()
