"""Mirage training on Modal GPUs. Nothing here runs unless you call it.

    modal run modal_mirage_train.py::speed --gpu L40S          # seconds per step on synthetic batches, no dataset needed
    modal run --detach modal_mirage_train.py::dense --name head_a --gpu L40S --minutes 20 --args "--scope head --rows 6000 --steps 4000"
    modal run --detach modal_mirage_train.py::lora --name lora_a --perception head_a --gpu L40S --minutes 20
    modal volume get solar-baselines mirage/runs/head_a $SOLAR_WORK/mirage/runs/

The same scripts run as on a local GPU. Data is the train+val pack made by scripts/pack_dataset.py: the container never holds
test images. ``--minutes`` stops training early and still exports and scores; the container is killed 10 minutes later. A
finished run is never overwritten. A run that was cut off (preemption, spend limit) continues from its last checkpoint on the
volume when the same command is given again; within its time window a preempted one does so by itself.
"""
from __future__ import annotations

import hashlib
import json
import os
import shlex
import shutil
import subprocess
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
CODE, VOL, WORK, DATA = "/root/code", "/vol", "/root/work", "/root/data"
# USD per second, modal.com/pricing read 2026-12-25.
GPU_PRICE = {"A10": 0.000275, "L40S": 0.000553, "A100-40GB": 0.000608}
CORES, MEM_GIB = 12, 32
PACK = "solar512_trainval"

app = modal.App("solar-mirage-train")
vol = modal.Volume.from_name("solar-baselines", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11").apt_install("libatomic1")
    .pip_install("cactus-compute[train]==4.4.1", "jax[cuda12]==0.10.2", "flax==0.12.8", "optax==0.2.9", "numpy==2.4.6",
                 "pandas==3.1.2", "pillow==13.0.0", "opencv-python-headless==5.1.0.95", "safetensors==0.8.0", "sentencepiece==0.2.3")
    .env({"CACTUS_TELEMETRY": "0", "SOLAR_WORK": WORK, "PYTHONPATH": CODE, "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.9"})
    .add_local_dir(HERE / "solar", f"{CODE}/solar", copy=True, ignore=lambda f: f.suffix not in (".py", ".json") or "baselines" in f.parts)
    .add_local_file(HERE / "scripts/mirage_fetch.py", f"{CODE}/scripts/mirage_fetch.py", copy=True)
    .run_commands(f"python {CODE}/scripts/mirage_fetch.py")  # weights and checksums baked in, no GPU time spent on it
    .add_local_dir(HERE / "scripts", f"{CODE}/scripts", ignore=lambda f: not (f.name.startswith("mirage_") and f.suffix == ".py"))
)
common = dict(image=image, volumes={VOL: vol}, cpu=CORES, memory=MEM_GIB * 1024, retries=0, max_containers=6)


def rate(gpu):
    return GPU_PRICE[gpu] + CORES * 0.0000131 + MEM_GIB * 0.00000222


def unpack():
    """Pack -> container disk, checking its SHA-256 on the way; adds instances.csv, which the pack does not have."""
    began = time.time(); Path(DATA).mkdir(parents=True, exist_ok=True)
    expected = json.loads(Path(VOL, PACK + ".json").read_text()); digest = hashlib.sha256()
    tar = subprocess.Popen(["tar", "-xf", "-", "-C", DATA], stdin=subprocess.PIPE)
    with open(Path(VOL, PACK + ".tar"), "rb") as f:
        while chunk := f.read(1 << 24):
            digest.update(chunk); tar.stdin.write(chunk)
    tar.stdin.close()
    if tar.wait() or digest.hexdigest() != expected["tar_sha256"]:
        raise RuntimeError(f"{PACK}: tar exit code {tar.returncode} or wrong SHA-256 {digest.hexdigest()}")
    dataset = Path(DATA, "solar512_pack"); shutil.copy(Path(VOL, "mirage/instances.csv"), dataset / "instances.csv")
    os.environ["SOLAR512"] = str(dataset)
    pack = {k: expected.get(k) for k in ("rows", "tar_sha256", "content_sha256")}; print("unpacked", pack["rows"], round(time.time() - began), "s", flush=True)
    return pack


def run_and_copy(command, cwd, folder, out, commit, every=20):
    """Run the script; whenever it has saved its weights (saved_step.txt changes), copy them to the volume, so a killed job keeps them."""
    process, copied = subprocess.Popen(command, cwd=cwd), None
    while True:
        try:
            return process.wait(every)
        except subprocess.TimeoutExpired:
            step = folder / "saved_step.txt"
            if step.exists() and (now := step.read_text()) != copied:
                for name in ("state.safetensors", "params.safetensors", "log.jsonl", "config.json", "saved_step.txt"):
                    if (folder / name).exists():  # renamed when complete: the volume may commit on its own in the middle of a copy
                        shutil.copy(folder / name, out / f"{name}.part"); os.replace(out / f"{name}.part", out / name)
                commit(); copied = now


def guarded(kind, name, gpu, minutes, command, folder, launched):
    """Run one script unless it was launched too long ago, continuing from the volume's checkpoint if there is one, then copy its folder to the volume and print the cost."""
    vol.reload(); out = Path(VOL, "mirage", kind, name); began = time.time()
    if (out / "modal.json").exists():
        raise RuntimeError(f"{name} is finished; choose another --name")
    if time.time() - launched > (minutes + 10) * 60:
        raise RuntimeError(f"{name} was launched too long ago; launch it again to continue from its last checkpoint")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "state.safetensors").exists():  # an earlier launch was cut off: continue, do not start again
        shutil.copytree(out, folder, dirs_exist_ok=True); command = [*command, "--resume"]
        print("continuing from step", (out / "saved_step.txt").read_text(), flush=True)
    pack = unpack(); code = run_and_copy(command, CODE, Path(folder), out, vol.commit)
    if Path(folder).exists():
        shutil.copytree(folder, out, dirs_exist_ok=True)
    result = {"name": name, "gpu": gpu, "exit": code, "seconds": round(time.time() - began),
              "est_usd": round((time.time() - began) * rate(gpu), 2), "command": command, "dataset": pack}
    if code == 0:
        (out / "modal.json").write_text(json.dumps(result, indent=1))
    vol.commit(); print("RESULT", json.dumps(result), flush=True)
    if code:
        raise RuntimeError(f"{command[1]} failed with exit code {code}")
    return result


def fetch_photos(ids):
    """Download COCO train2017 images by id to the container's disk; returns the folder."""
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor
    folder = Path(WORK, "photos"); folder.mkdir(parents=True, exist_ok=True)

    def one(i):
        name = f"{int(i):012d}.jpg"
        for attempt in range(4):
            try:
                (folder / name).write_bytes(urllib.request.urlopen(f"https://s3.amazonaws.com/images.cocodataset.org/train2017/{name}", timeout=30).read()); return
            except OSError:
                time.sleep(2 * attempt)
        raise RuntimeError(f"cannot download {name}")
    with ThreadPoolExecutor(32) as pool:
        list(pool.map(one, ids))
    print("photos", len(ids), flush=True)
    return str(folder)


@app.function(gpu="L40S", timeout=3600, **common)
def train_dense(name, gpu, minutes, args, launched, ids="", photos=""):
    if photos:  # ordinary photos, COCO train2017 by image id
        args = [*args, "--keep-images", fetch_photos(photos.split())]
    if ids:
        Path(WORK).mkdir(parents=True, exist_ok=True); Path(WORK, "ids.txt").write_text(ids); args = [*args, "--ids-file", f"{WORK}/ids.txt"]
    if "--init" in args:  # a run name on the volume
        i = args.index("--init") + 1; vol.reload()
        shutil.copytree(Path(VOL, "mirage/runs", args[i]), f"{WORK}/mirage/runs/{args[i]}", dirs_exist_ok=True); args[i] = f"{WORK}/mirage/runs/{args[i]}"
    command = ["python", "scripts/mirage_train_dense.py", "--name", name, "--workers", str(2 * CORES - 2), "--minutes", str(minutes), *args]
    return guarded("runs", name, gpu, minutes, command, f"{WORK}/mirage/runs/{name}", launched)


@app.function(gpu="L40S", timeout=3600, **common)
def train_lora(name, gpu, minutes, perception, rows_per_source, args, launched, answers="", ids=""):
    vol.reload(); extra = []
    if perception:
        shutil.copytree(Path(VOL, "mirage/runs", perception), f"{WORK}/mirage/runs/{perception}", dirs_exist_ok=True)
        extra = ["--perception", f"{WORK}/mirage/runs/{perception}"]
    data, more = f"{WORK}/mirage/lora/data", []
    if answers:
        photos = fetch_photos([json.loads(line)["image_id"] for line in answers.splitlines()]); Path(WORK, "answers.jsonl").write_text(answers)
        more = ["--photo-answers", f"{WORK}/answers.jsonl", "--photos", photos]
    chosen = []
    if ids:  # only these training tiles
        Path(WORK).mkdir(parents=True, exist_ok=True); Path(WORK, "ids.txt").write_text(ids); chosen = ["--ids-file", f"{WORK}/ids.txt"]
    command = ["bash", "-c", shlex.join(["python", "scripts/mirage_make_jsonl.py", "--out", data, "--train-per-source", str(rows_per_source), *more, *chosen]) + " && "
               + shlex.join(["python", "-u", "scripts/mirage_lora.py", "--name", name, "--data", data, *extra, *args])]
    return guarded("lora", name, gpu, minutes, command, f"{WORK}/mirage/lora/{name}", launched)


@app.function(gpu="L40S", timeout=900, **common)
def measure(gpu):
    done = subprocess.run(["python", "scripts/mirage_speed.py"], cwd=CODE, capture_output=True, text=True)
    return gpu, done.stdout[-3000:], done.stderr[-1500:] if done.returncode else ""


def limits(gpu, minutes):
    print(f"at most {(minutes + 10) * 60 * rate(gpu):.2f} USD on {gpu} ({rate(gpu) * 3600:.2f} USD/h)")
    return dict(gpu=gpu, timeout=int((minutes + 10) * 60))


@app.local_entrypoint()
def dense(name: str, gpu: str = "L40S", minutes: float = 20, args: str = "", ids_file: str = "", photos_file: str = ""):
    print(train_dense.with_options(**limits(gpu, minutes)).remote(name, gpu, minutes, shlex.split(args), time.time(), Path(ids_file).read_text() if ids_file else "", Path(photos_file).read_text() if photos_file else ""))


@app.local_entrypoint()
def lora(name: str, perception: str = "", gpu: str = "L40S", minutes: float = 20, rows_per_source: int = 1056, args: str = "", photo_answers: str = "", ids_file: str = ""):
    print(train_lora.with_options(**limits(gpu, minutes)).remote(name, gpu, minutes, perception, rows_per_source, shlex.split(args), time.time(), Path(photo_answers).read_text() if photo_answers else "", Path(ids_file).read_text() if ids_file else ""))


@app.local_entrypoint()
def speed(gpu: str = "L40S"):
    calls = [measure.with_options(gpu=g).spawn(g) for g in gpu.split(",")]
    for g, out, err in (c.get() for c in calls):
        print(f"== {g}, {rate(g) * 3600:.2f} USD/h\n{out}\n{err}")
