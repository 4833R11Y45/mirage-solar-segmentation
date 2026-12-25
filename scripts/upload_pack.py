"""Upload a pack to a Modal volume in parts, one after the other; rerun to continue.

    upload_pack.py work/pack/solar512_trainval.tar --volume solar-baselines

Modal's upload credentials expire after roughly 25 minutes and a file over 1 GB restarts from zero, so on a
slow uplink a large tar never arrives. Parts of 512 MB do, and a failure costs one part. The volume gets
<name>/part_000 ... and, last, <name>/pack.json with the part count and the SHA-256 of the whole tar.
modal_app.py joins the parts while unpacking.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def modal(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "modal", "volume", *args], capture_output=True, text=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tar", type=Path)
    ap.add_argument("--volume", default="solar-baselines")
    ap.add_argument("--part-mb", type=int, default=512)
    ap.add_argument("--attempts", type=int, default=6, help="per part")
    args = ap.parse_args()
    info = json.loads(args.tar.with_suffix(".json").read_text())
    size, part = args.tar.stat().st_size, args.part_mb * 1024 * 1024
    if size != info["bytes"]:
        sys.exit(f"{args.tar} has {size} bytes, its .json says {info['bytes']}; run pack_dataset.py again")
    n, name = -(-size // part), args.tar.stem
    # The marker names the tar and part size, so parts of another pack are never mixed in.
    done_path = args.tar.with_name(f"{name}.{info['tar_sha256'][:12]}.{args.part_mb}.uploaded")
    done = set(done_path.read_text().split()) if done_path.exists() else set()

    def put(source: Path, target: str) -> None:
        for attempt in range(1, args.attempts + 1):
            r = modal("put", "--force", args.volume, str(source), target)
            if r.returncode == 0:
                return
            print(f"{target}: attempt {attempt} failed", flush=True)  # the raw message contains signed URLs
            time.sleep(min(60, 10 * attempt))
        sys.exit(f"{target} failed {args.attempts} times; rerun the same command to continue")

    start = time.time()
    with tempfile.TemporaryDirectory(dir=args.tar.parent) as tmp, args.tar.open("rb") as f:
        for i in range(n):
            target = f"{name}/part_{i:03d}"
            if target in done:
                continue
            f.seek(i * part)
            piece = Path(tmp) / "piece"
            piece.write_bytes(f.read(part))
            t = time.time()
            put(piece, target)
            with done_path.open("a") as log:
                log.write(target + "\n")
            print(f"{i + 1}/{n} {piece.stat().st_size / 1e6 / (time.time() - t):.1f} MB/s, {time.time() - start:.0f} s", flush=True)
        marker = Path(tmp) / "pack.json"
        marker.write_text(json.dumps({k: v for k, v in info.items() if k != "tar"} | {"parts": n, "part_bytes": part}))
        put(marker, f"{name}/pack.json")
    print(f"uploaded {size} bytes in {n} parts, {time.time() - start:.0f} s in this run")


if __name__ == "__main__":
    main()
