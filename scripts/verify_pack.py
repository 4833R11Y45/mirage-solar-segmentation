"""Check a train+val pack against the dataset: rows, no test or flagged sample, identical pixels and labels."""

import argparse
import hashlib
import io
import json
import re
import sys
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.eval.select import DATASET, excluded, load_manifest, select  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("tar", type=Path)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--images", type=int, default=200, help="random images to decode and compare")
    args = ap.parse_args()
    m = load_manifest(args.dataset)
    forbidden = set(m[m["split"].isin(["test", "test_full"]) | excluded(m)]["sample_id"])
    want = {(s, i) for s in ("train", "val") for i in select(s, manifest=m)["sample_id"]}
    rng = np.random.default_rng(0)
    ordered = sorted(want)
    check = {ordered[i] for i in rng.choice(len(ordered), min(args.images, len(ordered)), replace=False)}
    merged = set(m[m["mask_merged"].astype(bool)]["sample_id"])
    found = {"images": set(), "masks": set(), "labels": set()}
    n_images = n_merged = 0
    with tarfile.open(args.tar) as tar:
        for info in tar:
            name = info.name.removeprefix("solar512_pack/")
            if name == "manifest.csv":
                manifest = tar.extractfile(info).read()
                continue
            if name == "pack.json":
                pack = json.loads(tar.extractfile(info).read())
                continue
            kind, split, sid = re.fullmatch(r"(?:yolo_seg/)?(images|masks|labels)/(train|val)/([^/]+)\.(?:webp|png|txt)", name).groups()
            assert (split, sid) not in found[kind], f"twice: {name}"
            found[kind].add((split, sid))
            if kind == "images":
                if (split, sid) in check:
                    a = np.asarray(Image.open(io.BytesIO(tar.extractfile(info).read())).convert("RGB"))
                    b = np.asarray(Image.open(args.dataset / "images" / split / f"{sid}.png").convert("RGB"))
                    assert np.array_equal(a, b), f"pixels differ: {sid}"
                    n_images += 1
                continue
            data = tar.extractfile(info).read()
            original = args.dataset / ("masks" if kind == "masks" else "yolo_seg/labels") / split / Path(name).name
            assert data == original.read_bytes(), f"differs from the dataset: {name}"
            n_merged += kind == "masks" and sid in merged
    for kind, ids in found.items():
        assert ids == want, f"{kind}: {len(ids)} packed, {len(want)} expected"
    assert not {i for _, i in want} & forbidden
    assert not {i for ids in found.values() for _, i in ids} & forbidden
    assert hashlib.sha256(manifest).hexdigest() == pack["manifest_sha256"]
    print(json.dumps({"ok": True, "rows": pack["rows"], "images_compared": n_images, "merged_masks_packed": n_merged,
                      "merged_masks_in_dataset": m[m["mask_merged"].astype(bool)]["split"].value_counts().to_dict(),
                      "all_masks_and_labels_identical": True, "test_or_flagged_ids": 0, "manifest_sha256": pack["manifest_sha256"]}))


if __name__ == "__main__":
    main()
