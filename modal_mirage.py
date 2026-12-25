"""Mirage predictions in parallel Modal CPU containers, with the output of scripts/mirage_predict.py.

    python -m solar.mirage_modal.store --split val --split test --split test_full      # images, once
    modal run modal_mirage.py --arm mirage_base --split val --weights mirage.cact --out preds --keywords "solar panel"

Rerun the same command after a failure: finished rows are skipped. See docs/modal.md.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from pathlib import Path

import modal
import modal.experimental

HERE = Path(__file__).resolve().parent
CODE, VOL = "/root/code", "/vol"
IDLE_S = 5
if (HERE / "solar").is_dir():
    sys.path.insert(0, str(HERE))
from solar.mirage_modal.store import VOLUME  # noqa: E402

app = modal.App("solar-mirage")
volume = modal.Volume.from_name(VOLUME, create_if_missing=True)
FILES = ["__init__.py", "mirage/__init__.py", "mirage/decode.py", "mirage_modal/__init__.py", "mirage_modal/store.py", "mirage_modal/worker.py"]
# Debian is only for measuring how much the results depend on the base image; see the docs.
base = (modal.Image.debian_slim(python_version="3.11") if os.environ.get("MIRAGE_BASE_IMAGE") == "debian"
        else modal.Image.from_registry("ubuntu:24.04", add_python="3.11").apt_install("ca-certificates"))
image = (
    base
    .pip_install("cactus-compute==4.4.1", "numpy==2.4.6", "pillow==13.0.0")
    .env({"CACTUS_TELEMETRY": "0", "PYTHONPATH": CODE})
    # The engine is a separate download pinned by checksum in cactus-compute; bake it in.
    .run_commands("python -c \"from cactus.agent import fetch; print(fetch.fetch_library(dest_dir=fetch.engine_cache_dir()))\"")
)
for name in FILES:
    image = image.add_local_file(HERE / "solar" / name, f"{CODE}/solar/{name}")


@app.function(image=image, volumes={VOL: volume.read_only()}, cpu=(1.0, 1.0), memory=512, timeout=900, retries=2,
              max_containers=20, scaledown_window=IDLE_S)
def predict(job: dict) -> dict:
    from solar.mirage_modal import worker

    result = worker.run(job, VOL)
    if result.get("rejected"):
        modal.experimental.stop_fetching_inputs()  # this container exits; the job goes to another one
    return result


def run_jobs(fn, jobs, slots, max_rejects):
    """Yield (result or exception) per call, including rejected ones. One thread per container slot, so that a job
    rejected by a host with the wrong CPU is sent again at once instead of after the whole batch."""
    waiting, results, stop = queue.Queue(), queue.Queue(), threading.Event()
    for job in jobs:
        waiting.put(job)

    def slot():
        while not stop.is_set():
            try:
                job = waiting.get_nowait()
            except queue.Empty:
                return
            while not stop.is_set():
                try:
                    r = fn.remote(job)
                except Exception as error:
                    results.put(error)
                    break
                results.put(r)
                if not r.get("rejected"):
                    break
                time.sleep(2)  # let the rejecting container exit, or it gets the job again

    threads = [threading.Thread(target=slot, daemon=True) for _ in range(slots)]
    for t in threads:
        t.start()
    finished = rejects = 0
    try:
        while finished < len(jobs):
            r = results.get()
            if isinstance(r, dict) and r.get("rejected"):
                rejects += 1
                if rejects > max_rejects:
                    raise SystemExit(f"{rejects} containers had the wrong CPU vendor; rerun, or try another --region")
            else:
                finished += 1
            yield r
    finally:
        stop.set()


def arguments(argv):
    p = argparse.ArgumentParser(prog="modal run modal_mirage.py")
    p.add_argument("--arm", required=True); p.add_argument("--split", required=True, choices=["val", "test", "test_full"])
    p.add_argument("--weights", required=True); p.add_argument("--out", required=True, type=Path)
    p.add_argument("--rule", default="names", choices=["names", "all"]); p.add_argument("--min-score", type=float, default=0.0)
    p.add_argument("--conf", type=float); p.add_argument("--max-objects", type=int); p.add_argument("--keywords", nargs="*")
    p.add_argument("--note", default="", help="how thresholds/settings were chosen")
    p.add_argument("--ids-file", type=Path, help="only these sample ids, one per line"); p.add_argument("--limit", type=int)
    p.add_argument("--cores", type=float, default=1, help="physical cores per container (request and limit)")
    p.add_argument("--threads", type=int, default=1); p.add_argument("--memory-mb", type=int, default=512)
    p.add_argument("--kernels", default="avx2", choices=["avx2", "native"], help="native: whatever the host CPU has; results then vary by host")
    p.add_argument("--vendor", default="GenuineIntel", choices=["GenuineIntel", "AuthenticAMD", "any"],
                   help="CPU vendor that may run jobs; the engine's results differ between vendors")
    p.add_argument("--region", default="eu", choices=["", "us", "eu", "ap"], help="1.15 times the price; eu had the most Intel hosts")
    p.add_argument("--max-containers", type=int, default=20); p.add_argument("--rows-per-job", type=int, default=40)
    p.add_argument("--timeout", type=int, default=900, help="seconds per job"); p.add_argument("--retries", type=int, default=2)
    p.add_argument("--max-usd", type=float, default=1.0, help="stop when the upper bound of this run's cost passes this")
    p.add_argument("--inject-fault", action="store_true", help="test: the first job always fails half-way")
    return p.parse_args(argv)


@app.local_entrypoint()
def main(*argv):
    from cactus.agent.fetch import _sha256
    from solar.mirage_modal import collect, store

    a = arguments(argv)
    settings = {"mask_format": "bitmap", **({"conf": a.conf} if a.conf is not None else {}),
                **({"max_objects": a.max_objects} if a.max_objects else {}), **({"keywords": a.keywords} if a.keywords else {})}
    sha = _sha256(a.weights)
    folder = collect.Folder(a.out, a.arm, a.split, collect.arm_info(a.weights, sha, settings, a.rule, a.min_score, a.threads, a.note, a.kernels, a.vendor))
    images = store.local_images(a.split, a.ids_file.read_text().split() if a.ids_file else None, a.limit)
    todo = [i for i in images if i not in folder.done]
    print(f"{a.arm} {a.split}: {len(images)} rows, {len(todo)} to do", flush=True)
    calls, began, stopped = [], time.time(), ""
    if todo:
        index = store.available(volume, a.split, {i: images[i] for i in todo})
        if len(index) < len(todo):
            raise SystemExit(f"{len(todo) - len(index)} images are not on the volume: python -m solar.mirage_modal.store --split {a.split}")
        remote = f"weights/{sha}.cact"
        if not any(e.path == remote for e in volume.listdir("/", recursive=True)):
            with volume.batch_upload() as batch:
                batch.put_file(a.weights, f"/{remote}")
        base = {"weights": remote, "weights_sha256": sha, "settings": settings, "rule": a.rule, "min_score": a.min_score, "threads": a.threads, "kernels": a.kernels, "vendor": a.vendor}
        jobs = [{**base, "rows": [(i, index[i]) for i in todo[s:s + a.rows_per_job]]} for s in range(0, len(todo), a.rows_per_job)]
        jobs[0]["fault"] = a.inject_fault
        containers = min(a.max_containers, len(jobs))
        price = containers * collect.rate(a.cores, a.memory_mb / 1024, a.region)
        print(f"{len(jobs)} jobs, at most {containers} containers, {price * 3600:.2f} USD/h", flush=True)
        fn = predict.with_options(cpu=(a.cores, a.cores), memory=a.memory_mb, timeout=a.timeout, retries=a.retries,
                                  max_containers=a.max_containers, **({"region": a.region} if a.region else {}))
        began = time.time()
        for r in run_jobs(fn, jobs, containers, 60 * containers):
            if isinstance(r, BaseException):
                print(f"job failed: {type(r).__name__}: {str(r)[:200]}", flush=True)
                continue
            if r.get("rejected"):
                calls.append(r)
                continue
            rows = r.pop("rows")
            folder.add(rows)
            calls.append(r | {"n": len(rows)})
            print(f"{sum(c.get('n', 0) for c in calls)}/{len(todo)} rows, {time.time() - began:.0f} s", flush=True)
            if (time.time() - began) * price > a.max_usd:
                stopped = f"stopped at --max-usd {a.max_usd}"
                break
    problems = {k: v for k, v in folder.problems(list(images)).items() if v}
    if calls:
        report = {"arm": a.arm, "split": a.split, "cores": a.cores, "threads": a.threads, "kernels": a.kernels, "region": a.region, "memory_mb": a.memory_mb, "wall_s": round(time.time() - began),
                  "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **collect.usage(calls, a.cores, a.memory_mb / 1024, a.region, IDLE_S)}
        print("USAGE " + json.dumps(report), flush=True)
        with open(folder.arm / "modal_usage.jsonl", "a") as log:
            log.write(json.dumps(report) + "\n")
    if problems or stopped:
        raise SystemExit(f"INCOMPLETE {stopped} " + "; ".join(f"{k}: {len(v)} e.g. {v[:2]}" for k, v in problems.items()) + " - rerun the same command")
    print(f"COMPLETE: {len(images)} rows, one mask and one meta line each")
