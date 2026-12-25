"""CPU latency per tile, end to end (RGB array -> mask), at 1 thread and at all threads.

    bench_cpu.py --arm segformer_b0_ft [--arm ...]

Works for any arm whose arm.json has {"predictor": {"factory": "module:function", "kwargs": {...}}}.
The factory is called as factory(threads=N, **kwargs) and returns a callable that takes a 512x512x3
uint8 RGB array and returns the mask. File decoding is not timed. Results go to <root>/bench/cpu__<arm>.json.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.eval import contract  # noqa: E402
from solar.eval.select import DATASET, WORK, image_path, select, subset  # noqa: E402

MAX_BUSY = 8.0  # percent of all logical CPUs, over 4 s


def wait_idle(patience: float) -> float:
    """CPU use in percent just before a run; waits up to ``patience`` seconds for it to fall below MAX_BUSY.
    Measured directly, because the load average still contains our own previous run for minutes."""
    import psutil

    deadline = time.time() + patience
    while (busy := psutil.cpu_percent(interval=4)) > MAX_BUSY and time.time() < deadline:
        pass
    return busy


def tile_list(root: Path, dataset: Path) -> list[str]:
    """100 usable test tiles, as equal as possible per source, seed 0. Written once, then reused by every arm."""
    path = root / "bench" / "tiles.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(subset(select("test", dataset), 100, ["source"], seed=0)["sample_id"]) + "\n")
    return path.read_text().split()


def worker(args) -> None:
    """Runs in a fresh process so that thread settings and memory do not leak between runs."""
    import cv2
    import numpy as np
    import psutil

    cv2.setNumThreads(args.worker)
    from solar.baselines.data import read_rgb

    spec = contract.read_arm(args.arm[0], args.root)["predictor"]
    module, function = spec["factory"].split(":")
    t0 = time.perf_counter()
    predict = getattr(importlib.import_module(module), function)(threads=args.worker, **spec["kwargs"])
    load_ms = (time.perf_counter() - t0) * 1000
    tiles = tile_list(args.root, args.dataset)[: args.tiles]
    images = [read_rgb(image_path(args.dataset, "test", t)) for t in tiles]
    predict(images[0])  # warm-up
    ms = []
    for im in images:
        t0 = time.perf_counter()
        predict(im)
        ms.append((time.perf_counter() - t0) * 1000)
    print("RESULT" + json.dumps({"threads": args.worker, "tiles": len(ms), "median_ms": float(np.median(ms)),
                                 "p90_ms": float(np.percentile(ms, 90)), "load_ms": load_ms,
                                 "rss_mb": psutil.Process().memory_info().rss / 1e6, "per_tile_ms": [round(v, 2) for v in ms]}))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--root", type=Path, default=WORK)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--tiles", type=int, default=100)
    ap.add_argument("--allow-load", action="store_true", help="measure on a busy machine; the result is marked unreliable")
    ap.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.worker:
        return worker(args)
    tile_list(args.root, args.dataset)
    for arm in args.arm:
        busy = wait_idle(0 if args.allow_load else 120)
        if busy > MAX_BUSY and not args.allow_load:
            sys.exit(f"{busy:.0f}% of the CPU is in use; other jobs would distort the timing (--allow-load overrides)")
        result = {"arm": arm, "cpu_busy_percent_at_start": busy, "reliable": busy <= MAX_BUSY, "cpu": cpu_name(),
                  "platform": platform.platform(), "versions": versions(),
                  "logical_cpus": os.cpu_count(), "file_bytes": contract.read_arm(arm, args.root).get("file_bytes")}
        for key, n in (("one_thread", 1), ("all_threads", os.cpu_count())):
            env = os.environ | {v: str(n) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")} | {"CUDA_VISIBLE_DEVICES": ""}
            cmd = [sys.executable, __file__, "--arm", arm, "--root", str(args.root), "--dataset", str(args.dataset),
                   "--tiles", str(args.tiles), "--worker", str(n)]
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
            lines = [x for x in r.stdout.splitlines() if x.startswith("RESULT")]
            if r.returncode or not lines:
                sys.exit(f"{arm} with {n} threads failed:\n{r.stderr[-3000:]}")
            result[key] = json.loads(lines[0][6:])
        contract.write_json(args.root / "bench" / f"cpu__{arm}.json", result)
        print(json.dumps({"arm": arm, "busy": busy, "reliable": result["reliable"], "file_mb": round((result["file_bytes"] or 0) / 1e6, 2),
                          **{k: {m: round(result[k][m], 1) for m in ("median_ms", "p90_ms")} for k in ("one_thread", "all_threads")}}), flush=True)


def versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    out = {"python": platform.python_version()}
    for name in ("onnxruntime", "onnxruntime-gpu", "torch", "numpy"):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            pass
    return out


def cpu_name() -> str:
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.split(":")[1].strip()
    return platform.processor()


if __name__ == "__main__":
    main()
