"""Modal jobs for the two baselines. Nothing here runs unless you call it.

Data first, by one of two routes (docs/modal.md compares them):
    modal run --detach modal_dataset.py                                      # build it in the cloud from the public sources
    python scripts/upload_pack.py work/pack/solar512_trainval.tar            # or upload a pack made by pack_dataset.py

Then:
    modal run modal_app.py::probe --gpu A10       # minutes and USD per full epoch; pick --epochs and --minutes from it
    modal run --detach modal_app.py::launch --model segformer --gpu A10 --epochs 40 --minutes 120
    modal run --detach modal_app.py::launch --model yolo      --gpu A10 --epochs 100 --minutes 180
    modal volume get solar-baselines runs/segformer_b0 work/runs/

Spending limits: ``--minutes`` stops training after the last epoch that fits. The container timeout is
10 minutes later. There are no retries and one container per function. Modal restarts a preempted run by
itself; it then continues from the last epoch saved on the volume, and ``begin`` refuses a restart that
comes after the run's time window, so repeated preemption cannot spend without limit.

More epochs later: ``launch`` with the same --name, a larger --epochs and --extend continues a finished run.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import threading
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
VOL, DATA = "/vol", "/root/data"
CODE = "/root/code"

# USD per second, modal.com/pricing read 2026-12-25. CPU is per physical core, memory per GiB.
GPU_PRICE = {"T4": 0.000150, "L4": 0.000206, "A10": 0.000275, "L40S": 0.000553, "A100-40GB": 0.000608}
CPU_PRICE, MEM_PRICE = 0.0000131, 0.00000222
CORES, GIB_PER_CORE = 12, 2  # defaults; --cores changes them

app = modal.App("solar-baselines")
vol = modal.Volume.from_name("solar-baselines", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements(str(HERE / "requirements_modal.txt"))
    .run_commands("pip install --no-deps ultralytics==8.4.255 ultralytics-thop==2.2.7")
    .env({"PYTHONPATH": CODE, "HF_HOME": "/root/hf", "YOLO_CONFIG_DIR": "/root/yolo_cfg"})
    # Weights are baked into the image so that GPU time is not spent downloading them.
    .run_commands("python -c \"from transformers import SegformerForSemanticSegmentation as S; "
                  "S.from_pretrained('nvidia/segformer-b0-finetuned-ade-512-512')\"",
                  "cd /root && python -c \"from ultralytics import YOLO; YOLO('yolo26n-seg.pt'); YOLO('yolo26n.pt')\"")
    .add_local_dir(HERE / "solar", f"{CODE}/solar", ignore=["**/__pycache__", "mirage/**"])
)
common = dict(image=image, volumes={VOL: vol}, cpu=CORES, memory=CORES * GIB_PER_CORE * 1024, retries=0, max_containers=1)


def rate(gpu: str, cores: int = CORES) -> float:
    """USD per second of one container."""
    return GPU_PRICE[gpu] + cores * (CPU_PRICE + GIB_PER_CORE * MEM_PRICE)


def on(fn, gpu: str, cores: int, minutes: float):
    # (request, limit): without the limit a container may use, and is charged for, more cores.
    return fn.with_options(gpu=gpu, cpu=(cores, cores), memory=cores * GIB_PER_CORE * 1024, timeout=int((minutes + 10) * 60))


def unpack(name: str = "solar512_trainval", folder: str = "solar512_pack") -> tuple[Path, dict]:
    """Extract to the container disk, checking the SHA-256 of the tar on the way.

    The volume holds <name>.tar with <name>.json (modal_dataset.py) or <name>/part_* with <name>/pack.json
    (upload_pack.py). Returns the dataset folder and its pack.json plus the seconds taken.
    """
    t = time.time()
    single, parts = Path(VOL) / f"{name}.tar", Path(VOL) / name
    if single.exists():
        expected, files = json.loads(single.with_suffix(".json").read_text()), [single]
    elif (parts / "pack.json").exists():
        expected = json.loads((parts / "pack.json").read_text())
        files = [parts / f"part_{i:03d}" for i in range(expected["parts"])]
    else:
        raise RuntimeError(f"no {name}.tar and no complete {name}/ on the volume; see the top of modal_app.py")
    Path(DATA).mkdir(exist_ok=True)
    digest = hashlib.sha256()
    tar = subprocess.Popen(["tar", "-xf", "-", "-C", DATA], stdin=subprocess.PIPE)
    for path in files:
        with path.open("rb") as f:
            while chunk := f.read(1 << 24):
                digest.update(chunk)
                tar.stdin.write(chunk)
    tar.stdin.close()
    if tar.wait() or digest.hexdigest() != expected["tar_sha256"]:
        raise RuntimeError(f"{name}: tar exit code {tar.returncode}, SHA-256 {digest.hexdigest()}, expected {expected['tar_sha256']}")
    dataset = Path(DATA) / folder
    pack = json.loads((dataset / "pack.json").read_text())
    if hashlib.sha256((dataset / "manifest.csv").read_bytes()).hexdigest() != pack["manifest_sha256"]:
        raise RuntimeError("manifest.csv does not match pack.json")
    return dataset, pack | {k: expected.get(k) for k in ("tar_sha256", "content_sha256", "compared_with_local_pack")} | {"unpack_s": round(time.time() - t)}


def begin(run: Path, minutes: float, extend: bool) -> None:
    """Refuse to touch a finished run unless it is being extended, and to restart one whose time window has passed."""
    vol.reload()
    finished, marker = (run / "summary.json").exists(), run / "started.json"
    if finished and not extend:
        raise RuntimeError(f"{run.name} is finished; choose another --name, or --extend with more epochs")
    if marker.exists() and not finished:
        age = (time.time() - json.loads(marker.read_text())["time"]) / 60
        if age > minutes + 10:
            raise RuntimeError(f"{run.name} started {age:.0f} min ago; delete {marker} to continue it on purpose")
        print(f"restart after {age:.0f} min", flush=True)
    else:
        run.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"time": time.time()}))
        vol.commit()


class Usage:
    """GPU utilisation, GPU memory and CPU cores in use, sampled every 5 s: shows what limits the training speed."""

    def __init__(self):
        self.samples, self.start = [], time.time()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        used, at = _cpu_seconds(), time.time()
        while True:
            time.sleep(5)
            q = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True).stdout.split(",")
            now, t = _cpu_seconds(), time.time()
            cores = None if now is None or used is None else round((now - used) / (t - at), 1)
            if len(q) == 2:
                self.samples.append([round(t - self.start), int(q[0]), int(q[1]), cores])
            used, at = now, t


def _cpu_seconds() -> float | None:
    """CPU time of this container so far (cgroup v2), if the file exists."""
    stat = Path("/sys/fs/cgroup/cpu.stat")
    return int(stat.read_text().split()[1]) / 1e6 if stat.exists() else None


def _finish(run: Path, name: str, gpu: str, cores: int, pack: dict, usage: Usage, summary: dict) -> dict:
    seconds = summary["seconds"] + pack["unpack_s"]
    result = {"run": name, "gpu": gpu, "cores": cores, "est_cost_usd": round(seconds * rate(gpu, cores), 3), "dataset": pack,
              "usage_t_gpu%_mb_cores": usage.samples[:: max(1, len(usage.samples) // 60)]}
    result |= {k: v for k, v in summary.items() if k != "history"}
    (run / "modal.json").write_text(json.dumps(result, indent=1))
    vol.commit()
    print("RESULT " + json.dumps(result), flush=True)
    return result


@app.function(gpu="L40S", timeout=30 * 60, **common)
def train_segformer(name: str, gpu: str, cores: int, epochs: int, batch: int, minutes: float, limit_train: int | None = None,
                    limit_val: int | None = None, extend: bool = False, jitter: float = 0.0,
                    ids: list[str] | None = None, epoch_images: int | None = None):
    from solar.baselines import segformer

    run = Path(VOL) / "runs" / name
    begin(run, minutes, extend)
    usage = Usage()
    dataset, pack = unpack()
    out = segformer.train(dataset, run, epochs=epochs, batch=batch, workers=2 * cores - 2, jitter=jitter, limit_train=limit_train,
                          limit_val=limit_val, max_minutes=minutes, on_checkpoint=vol.commit, ids=ids, epoch_images=epoch_images)
    return _finish(run, name, gpu, cores, pack, usage, out)


@app.function(gpu="L40S", timeout=30 * 60, **common)
def train_yolo(name: str, gpu: str, cores: int, epochs: int, batch: int, minutes: float, limit_train: int | None = None,
                    limit_val: int | None = None, extend: bool = False, jitter: float = 0.0,
                    ids: list[str] | None = None, epoch_images: int | None = None, extra_ids: list[str] | None = None,
               stock: bool = False, seed: int = 0):
    from solar.baselines import yolo

    run = Path(VOL) / "runs" / name
    begin(run, minutes, extend)
    usage = Usage()
    dataset, pack = unpack()
    pool = unpack("solar512_pool", "solar512_pool")[0] if extra_ids else None
    out = yolo.train(dataset, run, layout=Path("/root/yolo_layout"), epochs=epochs, batch=batch, workers=2 * cores - 2,
                     device="0", limit_train=limit_train, limit_val=limit_val, max_minutes=minutes, on_checkpoint=vol.commit,
                     pretrained="/root/yolo26n-seg.pt", jitter=jitter, ids=ids, epoch_images=epoch_images, extra_ids=extra_ids, pool=pool, stock=stock, seed=seed)
    return _finish(run, name, gpu, cores, pack, usage, out)


@app.function(gpu="T4", timeout=30 * 60, **common)
def predict(arm: str, kind: str, weights: str, split: str):
    """Writes <vol>/preds/<arm>/. ``test`` needs a solar512_test pack on the volume. Free on the local GPU instead."""
    from solar.baselines import predict as p

    dataset, _ = unpack("solar512_trainval" if split == "val" else "solar512_test")
    out = p.run(arm, kind, Path(VOL) / weights, split, dataset, Path(VOL), device="cuda")
    vol.commit()
    return out


TRAIN = {"segformer": (train_segformer, "segformer_b0", 32), "yolo": (train_yolo, "yolo26n_seg", 64)}


@app.local_entrypoint()
def probe(gpu: str = "A10,L40S", cores: int = CORES, images: int = 3200, epochs: int = 3, minutes: float = 5, models: str = "segformer,yolo"):
    """Three short epochs on a subset, for every model on every GPU, in parallel. The second one gives the
    throughput: the first includes warm-up, and the last YOLO epoch runs without mosaic."""
    calls = []
    for g in gpu.split(","):
        for m in models.split(","):
            fn, _, batch = TRAIN[m]
            calls.append((m, g, on(fn, g, cores, minutes).spawn(
                f"probe_{g}_{cores}c_{m}_{int(time.time())}", g, cores, epochs, batch, minutes, images, images // 5)))
    for m, g, c in calls:
        try:
            r = c.get()
        except Exception as e:  # one failure must not stop the others
            print(f"{m} on {g} FAILED: {type(e).__name__}: {e}")
            continue
        n = r["dataset"]["rows"]["train"]
        full = r["epoch_s"][1] * n / images  # val is 1/5 of train here and in the full set
        print(m, json.dumps(r))
        print(f"{m} on {g} with {cores} cores: about {full / 60:.1f} min and {full * rate(g, cores):.3f} USD per full epoch "
              f"of {n} images, plus {r['dataset']['unpack_s']} s to unpack; this probe {r['est_cost_usd']} USD")


@app.local_entrypoint()
def launch(model: str, gpu: str = "A10", cores: int = CORES, epochs: int = 10, batch: int = 0, minutes: float = 40, name: str = "",
           extend: bool = False, jitter: float = 0.0, ids: str = "", epoch_images: int = 0, extra_ids: str = "", stock: bool = False, seed: int = 0):
    """--ids is a local file of training sample ids, --epoch-images repeats them to that many images per epoch.
    --extra-ids (YOLO only) is a local file of pool tiles to add; they must be on the volume as solar512_pool (pack_dataset.py, upload_pack.py).
    --stock (YOLO only) trains with the default augmentation of Ultralytics, --seed (YOLO only) sets the training seed."""
    fn, default_name, default_batch = TRAIN[model]
    ceiling = (minutes + 10) * 60 * rate(gpu, cores)
    print(f"{model} on {gpu}: {rate(gpu, cores) * 3600:.2f} USD/h, normally at most {ceiling:.2f} USD, about twice that if preempted near the end")
    print(on(fn, gpu, cores, minutes).remote(name or default_name, gpu, cores, epochs, batch or default_batch, minutes, extend=extend, jitter=jitter,
                                             ids=Path(ids).read_text().split() if ids else None, epoch_images=epoch_images or None,
                                             **({"extra_ids": Path(extra_ids).read_text().split()} if extra_ids else {}), **({"stock": True} if stock else {}), **({"seed": seed} if seed else {})))


@app.local_entrypoint()
def launch_predict(model: str, split: str = "val"):
    arm, weights = {"segformer": ("segformer_b0_ft", "runs/segformer_b0/best.pt"),
                    "yolo": ("yolo26n_seg_ft", "runs/yolo26n_seg/weights/best.pt")}[model]
    print(predict.remote(arm, model, weights, split))
