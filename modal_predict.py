"""ONNX predictions of a baseline in parallel Modal CPU containers; same output as scripts/predict_onnx.py.

    python -m solar.mirage_modal.store --split val --split test --split test_full      # images, once
    modal run modal_predict.py --arm yolo26n_seg_ft_onnx_int8 --kind yolo --weights work/weights/yolo.onnx --splits val,test,test_full

Containers get images and the ONNX file and return raw network results. Masks stay on the local machine: the
threshold is chosen here on val, and scoring is local. The volume holds images only (see solar/mirage_modal/store.py).
Latencies written this way come from shared cloud CPUs; use bench_cpu.py for speed.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
CODE, VOL, OUT = "/root/code", "/vol", "/baselines"
CORES, MEM_GIB = 1, 1.5
USD_PER_S = CORES * 0.0000131 + MEM_GIB * 0.00000222  # modal.com/pricing read 2026-12-25

app = modal.App("solar-baselines-predict")
images = modal.Volume.from_name("solar-mirage-eval", create_if_missing=True)
models = modal.Volume.from_name("solar-baselines", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("onnxruntime==1.32.0", "numpy==2.4.6", "pandas==3.1.2", "pillow==13.0.0", "opencv-python-headless==5.1.0.95")
    .env({"PYTHONPATH": CODE})
)
if modal.is_local():
    image = image.add_local_dir(HERE / "solar", f"{CODE}/solar", ignore=["**/__pycache__", "mirage/**"])
_predictors: dict = {}


def cpu_name() -> str:
    """Vendor and int8 instruction sets, which can change the results of quantized models."""
    info = dict([p.strip() for p in line.split(":", 1)] for line in open("/proc/cpuinfo") if ":" in line)
    flags = info.get("flags", "").split()
    return " ".join([info.get("vendor_id", "")] + [f for f in ("avx2", "avx_vnni", "avx512_vnni", "amx_int8") if f in flags])


@app.function(image=image, volumes={VOL: images.read_only(), OUT: models.read_only()}, cpu=(CORES, CORES), memory=int(MEM_GIB * 1024),
              timeout=900, retries=2, max_containers=30, scaledown_window=10)
def predict(job: dict) -> dict:
    import cv2
    import numpy as np
    from PIL import Image

    from solar.baselines.predict import GRID, pack_raw
    from solar.baselines.runtime import Predictor
    from solar.eval.shift import shifted
    from solar.mirage_modal.store import pixel_hash

    cv2.setNumThreads(1)
    started = time.time()
    if job["weights"] not in _predictors:
        path = f"{OUT}/{job['weights']}"
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != job["sha256"]:
            raise RuntimeError(f"{path} does not have the expected SHA-256")
        _predictors[job["weights"]] = Predictor(job["kind"], path, threads=CORES)
        _predictors[job["weights"]].raw(np.zeros((512, 512, 3), np.uint8))
    predictor, out = _predictors[job["weights"]], []
    for sid, entry in job["rows"]:
        with open(f"{VOL}/{entry['tar']}", "rb") as f:
            f.seek(entry["offset"])
            rgb = np.asarray(Image.open(io.BytesIO(f.read(entry["size"]))).convert("RGB"))
        if pixel_hash(rgb) != entry["pixels"]:
            raise RuntimeError(f"{sid}: decoded pixels differ from the local image")
        rgb = np.ascontiguousarray(shifted(rgb, fill=job["shift"])) if job["shift"] else rgb
        t = time.perf_counter()
        stored, instances = pack_raw(job["kind"], predictor.raw(rgb, GRID[0]))
        ms = (time.perf_counter() - t) * 1000
        out.append((sid, cv2.imencode(".png", stored, [cv2.IMWRITE_PNG_COMPRESSION, 3])[1].tobytes(), instances, ms))
    return {"rows": out, "seconds": time.time() - started, "cpu": cpu_name()}


def cloud_source(kind: str, weights: Path, sha: str, usage: dict, rows_per_job: int, shift: str | None):
    import cv2
    import numpy as np

    from solar.eval.select import DATASET
    from solar.mirage_modal import store

    remote = f"onnx/{sha}.onnx"
    if not usage.get("uploaded"):
        with models.batch_upload(force=True) as batch:
            batch.put_file(weights, f"/{remote}")
        usage["uploaded"] = True

    def source(rows):
        index = {}
        for split, g in rows.groupby("split"):
            wanted = {i: DATASET / "images" / split / f"{i}.png" for i in g["sample_id"]}
            index |= store.available(images, split, wanted)
        ids = rows["sample_id"].tolist()
        missing = [i for i in ids if i not in index]
        if missing:
            raise SystemExit(f"{len(missing)} images are not on the volume, e.g. {missing[0]}; run solar.mirage_modal.store for this split")
        base = {"kind": kind, "weights": remote, "sha256": sha, "shift": shift}
        jobs = [base | {"rows": [(i, index[i]) for i in ids[k:k + rows_per_job]]} for k in range(0, len(ids), rows_per_job)]
        for result in predict.map(jobs, order_outputs=False):
            usage["seconds"] = usage.get("seconds", 0) + result["seconds"]
            usage.setdefault("cpus", {})[result["cpu"]] = usage.get("cpus", {}).get(result["cpu"], 0) + len(result["rows"])
            for sid, png, instances, ms in result["rows"]:
                yield sid, cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED), instances, ms
    return source


@app.local_entrypoint()
def main(*argv):
    from solar.baselines import predict as local
    from solar.baselines.predict_cli import describe
    from solar.eval.contract import file_sha256
    from solar.eval.select import DATASET, WORK

    p = argparse.ArgumentParser(prog="modal run modal_predict.py")
    p.add_argument("--arm", required=True)
    p.add_argument("--kind", required=True, choices=("segformer", "yolo"))
    p.add_argument("--weights", required=True, type=Path, help=".onnx file")
    p.add_argument("--splits", default="val,test,test_full", help="val first: it sets the threshold")
    p.add_argument("--root", type=Path, default=WORK)
    p.add_argument("--limit", type=int, help="fixed stratified subset (smoke tests)")
    p.add_argument("--shift", nargs="?", const="mirror", choices=("mirror", "flat"), help="off-centre BDAPPV tiles; use with --splits test or val")
    p.add_argument("--rows-per-job", type=int, default=100)
    a = p.parse_args(argv)
    if a.weights.suffix != ".onnx":
        p.error("expected an .onnx file")
    a.root.mkdir(parents=True, exist_ok=True)
    sha, usage = file_sha256(a.weights), {}
    for split in a.splits.split(","):
        source = cloud_source(a.kind, a.weights, sha, usage, a.rows_per_job, a.shift)
        print(json.dumps(local.run(a.arm, a.kind, a.weights, split, DATASET, a.root, limit=a.limit if split != "test_full" else None,
                                   describe=describe(a.weights, a.kind), source=source, shift=a.shift)), flush=True)
    print("USAGE " + json.dumps({"arm": a.arm, "busy_s": round(usage["seconds"]), "est_cost_usd": round(usage["seconds"] * USD_PER_S, 3),
                                 "images_per_cpu": usage["cpus"]}), flush=True)
