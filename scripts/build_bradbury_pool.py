"""Tiles of the Bradbury GeoTIFFs that solar512 leaves out, in a folder of their own. Needs the finished dataset; does not change it.

    build_bradbury_pool.py [--out <folder>]        # default: solar512_pool/ in the work folder; repeat the command to continue

Two splits, with the same tile grid, masks and file layout as solar512:
    pool      every tile of the training GeoTIFFs that is not in the training set (all are empty: the training set holds every tile with a panel)
    val_full  the tiles of 12 whole validation GeoTIFFs that are not in val; with the val tiles of these images they are complete.
              The 12 are chosen by the rule that chose the 12 images of test_full: 3 per city, images with panels first, same seed.
"""

import argparse
import json
import logging
import random
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_solar512 import run_units  # noqa: E402
from solar.data import bradbury  # noqa: E402
from solar.data.common import INSTANCE_COLUMNS, MANIFEST_COLUMNS, SEED, write_atomic  # noqa: E402
from solar.eval.select import DATASET, POOL, load_manifest  # noqa: E402


def whole_images(scans: dict[str, dict], splits: dict[str, str], split: str, seed: int = SEED) -> list[str]:
    """The rule of ``bradbury.select_tiles`` for the complete images, for any split."""
    full = []
    for city in bradbury.CITIES:
        names = [n for n in sorted(scans) if splits[n] == split and scans[n]["city"] == city]
        random.Random(f"full-{seed}-{city}").shuffle(names)
        names.sort(key=lambda n: scans[n]["n_polygons"] == 0)
        full += names[: bradbury.TEST_FULL_PER_CITY]
    return sorted(full)


def left_out(scans: dict[str, dict], splits: dict[str, str], used: set[tuple[str, int]]) -> dict[str, dict[int, str]]:
    """{image: {tile index: "pool" or "val_full"}} for the tiles that are not in ``used``."""
    whole, out = set(whole_images(scans, splits, "val")), defaultdict(dict)
    for name in sorted(scans):
        split = "pool" if splits[name] == "train" else "val_full" if name in whole else None
        for i in range(len(scans[name]["panel"])) if split else ():
            if (name, i) not in used:
                out[name][i] = split
    return dict(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--out", type=Path, default=POOL)
    ap.add_argument("--workers", type=int, default=4, help="about 0.5 GB each")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    state = args.dataset / "_state"
    splits = json.loads((state / "bradbury_splits.json").read_text())
    scans = {p.stem: json.loads(p.read_text())["result"] for p in (state / "bradbury_scan").glob("*.json")}
    manifest = load_manifest(args.dataset)
    used = manifest[manifest["source"] == "bradbury"]
    if set(scans) != set(splits) or whole_images(scans, splits, "test") != sorted(used[used["in_test_full"].astype(bool)]["origin_id"].unique()):
        sys.exit("the scans in _state do not belong to this dataset; run build_solar512.py again (without --sample)")
    columns = {n: -(-s["width"] // bradbury.plan_tiles(1, 1).tile) for n, s in scans.items()}
    chosen = left_out(scans, splits, {(n, int(r) * columns[n] + int(c)) for n, r, c in zip(used["origin_id"], used["tile_row"], used["tile_col"])})
    for split in ("pool", "val_full"):
        for folder in ("images", "masks", "yolo_seg/images", "yolo_seg/labels"):
            (args.out / folder / split).mkdir(parents=True, exist_ok=True)
    units = run_units("bradbury", args.out, {n: (bradbury.build_image, n, scans[n]["city"], tiles, False, args.out) for n, tiles in chosen.items()}, args.workers)
    records = [r for u in units.values() for r in u["records"]]
    rows = pd.DataFrame([r["manifest"] for r in records], columns=MANIFEST_COLUMNS).sort_values(["split", "sample_id"])
    for column in ("suspect_negative", "no_imagery"):  # not applicable to Bradbury
        rows[column] = False
    if rows["sample_id"].duplicated().any() or set(rows["sample_id"]) & set(manifest["sample_id"]):
        raise RuntimeError("a tile occurs twice")
    write_atomic(args.out / "instances.csv", pd.DataFrame([i for r in records for i in r["instances"]], columns=INSTANCE_COLUMNS).to_csv(index=False))
    write_atomic(args.out / "manifest.csv", rows.to_csv(index=False))
    (args.out / "splits").mkdir(exist_ok=True)
    write_atomic(args.out / "splits" / "bradbury_val_full.txt", "\n".join(whole_images(scans, splits, "val")) + "\n")
    print(rows.groupby("split")["has_panel"].agg(tiles="size", with_panel="sum"))


if __name__ == "__main__":
    main()
