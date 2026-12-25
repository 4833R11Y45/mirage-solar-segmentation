"""Download BDAPPV and Bradbury from their public sources into BDAPPV/ and Bradbury/, in $SOLAR_RAW or else in the repository.

    download_data.py                       # everything: about 53 GB
    download_data.py --only bdappv         # 8 GB, Hugging Face, pinned revision
    download_data.py --only bradbury       # 45 GB, figshare, every file checked against its published MD5
    download_data.py --only extract        # no download: BDAPPV test masks as files, for evaluate_published.py

Files that are already there with the right size are skipped, so an interrupted download continues when the command is
repeated. ``--verify`` checks their MD5 as well (Bradbury).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.eval.select import RAW  # noqa: E402

BDAPPV_REPO, BDAPPV_REVISION = "gabrielkasmi/bdappv", "b25145710c114dca17ea340d660c0a760f05d2f3"
FIGSHARE = {"annotations": 3385780, "Fresno": 3385828, "Oxnard": 3385807, "Stockton": 3385804, "Modesto": 3385789}
FILES = 601 + 3  # GeoTIFFs and annotation tables


def listing(article: int, attempts: int = 6) -> list[dict]:
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(f"https://api.figshare.com/v2/articles/{article}/files?page_size=1000", timeout=60) as r:
                return json.load(r)
        except OSError as e:
            if attempt == attempts:
                raise
            print(f"figshare article {article} attempt {attempt}: {e}", flush=True)
            time.sleep(5 * attempt)


def figshare_files() -> list[tuple[str, dict]]:
    out = []
    for folder, article in FIGSHARE.items():
        files = listing(article)
        out += [(folder, f) for f in files if f["name"].endswith(".csv" if folder == "annotations" else ".tif")]
    if len(out) != FILES:
        raise RuntimeError(f"figshare lists {len(out)} files, expected {FILES}")
    return out


def md5_of(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def fetch(folder: Path, f: dict, verify: bool = False, attempts: int = 6) -> int:
    path = folder / f["name"]
    if path.exists() and path.stat().st_size == f["size"] and (not verify or md5_of(path) == f["computed_md5"]):
        return f["size"]
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    for attempt in range(1, attempts + 1):
        try:
            md5 = hashlib.md5()
            with urllib.request.urlopen(f["download_url"], timeout=60) as r, part.open("wb") as out:
                while chunk := r.read(1 << 20):
                    md5.update(chunk)
                    out.write(chunk)
            if md5.hexdigest() == f["computed_md5"]:
                part.replace(path)
                return f["size"]
            error = "MD5 differs"
        except OSError as e:
            error = f"{type(e).__name__}: {e}"
        print(f"{f['name']} attempt {attempt}: {error}", flush=True)
        time.sleep(5 * attempt)
    raise RuntimeError(f"{f['name']}: no intact copy after {attempts} attempts")


def bradbury(target: Path, workers: int, verify: bool) -> None:
    files, start, done = figshare_files(), time.time(), 0
    with ThreadPoolExecutor(workers) as pool:
        for n, size in enumerate(pool.map(lambda x: fetch(target / x[0], x[1], verify), files), 1):
            done += size
            if n % 50 == 0 or n == len(files):
                print(f"Bradbury {n}/{len(files)} files, {done / 1e9:.1f} GB, {time.time() - start:.0f} s", flush=True)


def bdappv(target: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(BDAPPV_REPO, repo_type="dataset", revision=BDAPPV_REVISION, local_dir=target,
                      allow_patterns=["README.md", "google/*.parquet", "ign/*.parquet"])


def extract(source: Path, target: Path) -> None:
    """Test masks as PNG files and metadata.csv in the original order: what evaluate_published.py reads."""
    import pyarrow.parquet as pq

    for provider in ("google", "ign"):
        folder = target / provider / "test" / "mask"
        folder.mkdir(parents=True, exist_ok=True)
        rows, files = [], sorted((source / provider).glob("test-*.parquet"))
        if not files:
            sys.exit(f"no test parquet files in {source / provider}; run --only bdappv first")
        for f in files:
            for batch in pq.ParquetFile(f).iter_batches(256, columns=["identifiant", "mask", "has_mask", "split"]):
                for r in batch.to_pylist():
                    rows.append((r["identifiant"], r["has_mask"], r["split"]))
                    if r["has_mask"]:
                        (folder / f"{r['identifiant']}.png").write_bytes(r["mask"]["bytes"])
        with (target / provider / "metadata.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["identifiant", "has_mask", "split"])
            w.writerows(rows)
        print(f"{provider}: {sum(r[1] for r in rows)} test masks", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=("bdappv", "bradbury", "extract"))
    ap.add_argument("--target", type=Path, default=RAW, help="folder that gets BDAPPV/ and Bradbury/; default: $SOLAR_RAW, else the repository. The build reads the default")
    ap.add_argument("--workers", type=int, default=8, help="parallel downloads from figshare")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()
    if args.only in (None, "bdappv"):
        bdappv(args.target / "BDAPPV")
    if args.only in (None, "bdappv", "extract"):
        extract(args.target / "BDAPPV", args.target / "BDAPPV" / "extracted")
    if args.only in (None, "bradbury"):
        bradbury(args.target / "Bradbury", args.workers, args.verify)


if __name__ == "__main__":
    main()
