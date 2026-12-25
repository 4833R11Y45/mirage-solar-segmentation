"""Ordinary photos for the joint Mirage run: 4,000 random images of COCO train2017 (seed 0), of which the decoder step uses the first 1,056.

    coco_photos.py --out <new folder>            # about 650 MB of photos; repeat the command to continue

Writes <out>/images/<id>.jpg, <out>/keep_ids.txt (all photos) and <out>/subset.json (the decoder's photos, read by mirage_retention.py predict).
No COCO labels are used. The photos keep the licences of their Flickr authors; do not redistribute them.
"""
import argparse
import io
import json
import random
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://s3.amazonaws.com/images.cocodataset.org/"


def fetch(url: str, attempts: int = 5) -> bytes:
    for attempt in range(1, attempts + 1):
        try:
            return urllib.request.urlopen(url, timeout=600).read()
        except OSError:
            if attempt == attempts:
                raise
            time.sleep(3 * attempt)


def choose(ids: list[int], count: int) -> list[int]:
    return random.Random(0).sample(sorted(ids), count)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, default=4000)
    ap.add_argument("--decoder", type=int, default=1056, help="photos for the decoder step")
    ap.add_argument("--list-only", action="store_true", help="write the two lists, download no photos (enough for Modal)")
    args = ap.parse_args()
    (args.out / "images").mkdir(parents=True, exist_ok=True)
    listed = args.out / "keep_ids.txt"
    if not listed.exists():
        archive = zipfile.ZipFile(io.BytesIO(fetch(URL + "annotations/annotations_trainval2017.zip")))
        ids = choose([int(i["id"]) for i in json.loads(archive.read("annotations/captions_train2017.json"))["images"]], args.count)
        (args.out / "subset.json").write_text(json.dumps(ids[: args.decoder]))
        listed.write_text("\n".join(map(str, ids)) + "\n")
    ids = [int(i) for i in listed.read_text().split()]

    def photo(i: int) -> None:
        path = args.out / "images" / f"{i:012d}.jpg"
        if not path.exists():
            part = path.with_suffix(".part")
            part.write_bytes(fetch(f"{URL}train2017/{path.name}"))
            part.replace(path)

    if not args.list_only:
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(photo, ids))
    print(len(ids), "photos listed,", len(list((args.out / "images").glob("*.jpg"))), "downloaded, in", args.out)


if __name__ == "__main__":
    main()
