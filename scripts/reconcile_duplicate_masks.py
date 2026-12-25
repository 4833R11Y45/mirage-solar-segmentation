"""Merge the masks of byte-identical BDAPPV photos in a dataset that is already built.

Does what the build does (solar/data/reconcile.py), including the suspect_negative flags that
depend on it, but touches only the affected masks, labels and table rows. Originals are backed up first. A second run changes nothing.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_solar512 as build  # noqa: E402  (also puts the project on sys.path)
from solar.data import bdappv, reconcile  # noqa: E402
from solar.data.common import INSTANCE_COLUMNS, write_atomic  # noqa: E402


def read_text_table(path: Path) -> pd.DataFrame:
    """All cells as the text in the file, so untouched rows are written back unchanged."""
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def patch_tables(out: Path, index: pd.DataFrame, updates: dict, info: dict) -> dict[Path, str]:
    """New text of manifest.csv, instances.csv and summary.json."""
    manifest = read_text_table(out / "manifest.csv")
    instances = read_text_table(out / "instances.csv")
    if reconcile.MERGED not in manifest:
        manifest[reconcile.MERGED] = "False"
    position = {sid: i for i, sid in enumerate(manifest["sample_id"])}
    manifest = manifest.astype(object)
    before = manifest["suspect_negative"].copy()
    for sid, u in updates.items():
        manifest.loc[position[sid]] = [str(u.record["manifest"][c]) for c in manifest.columns]
    b = manifest[manifest["source"].str.startswith("bdappv")]
    suspect = reconcile.suspect_negatives(index, zip(b["sample_id"], b["origin_id"], b["has_panel"].eq("True")))
    flags = manifest["sample_id"].isin(suspect).astype(str)
    for sid, old, now in zip(manifest["sample_id"], before, flags):
        if old != now:
            print(f"suspect_negative {sid}: {old} -> {now}")
    manifest["suspect_negative"] = flags
    new = pd.DataFrame([r for u in updates.values() for r in u.record["instances"]], columns=INSTANCE_COLUMNS)
    instances = pd.concat([instances[~instances["sample_id"].isin(set(updates))], new.astype(str)])
    instances = instances.sort_values("sample_id", key=lambda s: s.map(position), kind="stable")
    texts = {out / "manifest.csv": manifest.to_csv(index=False), out / "instances.csv": instances.to_csv(index=False)}

    booleans = {c: manifest[c].eq("True") for c in ("has_panel", "suspect_negative", "no_imagery", reconcile.MERGED)}
    typed = manifest.assign(**booleans, n_instances=manifest["n_instances"].astype(int),
                            n_tiny_dropped=manifest["n_tiny_dropped"].astype(int))
    numbers = {c: instances[c].astype(int) for c in ("x0", "y0", "x1", "y1", "area_px", "hole_px")}
    summary = json.loads((out / "splits/summary.json").read_text())
    summary.update(build.summarise(typed, instances.assign(**numbers, in_yolo=instances["in_yolo"].eq("True"))))
    summary["bdappv"]["identical_photo_masks"] = info
    texts[out / "splits/summary.json"] = json.dumps(summary, indent=1, sort_keys=True) + "\n"
    return texts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="the built dataset")
    ap.add_argument("--backup", type=Path, required=True, help="where the originals go; existing files are kept")
    ap.add_argument("--check", action="store_true", help="only report what would change")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    out = args.out.expanduser().resolve()

    index = build.scan_bdappv(out, workers=2)
    splits, _ = bdappv.resolve_splits(index)
    table = read_text_table(out / "manifest.csv")
    ids = {f"{bdappv.PREFIX[p]}_{i}" for p, group in reconcile.duplicate_groups(index, splits) for i in group}
    rows = {r["sample_id"]: r for r in table[table["sample_id"].isin(ids)].to_dict("records")}
    wrong = [sid for sid, r in rows.items() if r["split"] != splits[r["origin_id"]]]
    if wrong or len(rows) != len(ids):
        raise RuntimeError(f"manifest does not match the source data: {wrong[:5]}, {len(rows)} of {len(ids)} rows")

    updates, info = build.with_retry(reconcile.plan_updates, index, splits, rows)
    todo = reconcile.stale_files(out, updates)
    tables = {p: t for p, t in patch_tables(out, index, updates, info).items() if p.read_bytes() != t.encode()}
    print(f"{info['groups']} groups of identical photos, {info['groups_with_different_masks']} with different masks, "
          f"{len(updates)} samples differ from their source mask")
    print(f"{len(todo)} mask/label files and {len(tables)} tables to write")
    if args.check or not (todo or tables):
        return
    for path in [*(p for u in updates.values() for p in u.paths(out)),
                 out / "manifest.csv", out / "instances.csv", out / "splits/summary.json"]:
        copy = args.backup / path.relative_to(out)
        if not copy.exists():
            copy.parent.mkdir(parents=True, exist_ok=True)
            tmp = copy.with_name(copy.name + ".tmp")
            shutil.copy2(path, tmp)
            tmp.replace(copy)
    reconcile.write_files(todo)
    for path, text in tables.items():
        write_atomic(path, text)
    print(f"written; originals in {args.backup}")


if __name__ == "__main__":
    main()
