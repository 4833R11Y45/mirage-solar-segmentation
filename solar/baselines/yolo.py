"""YOLO26n-seg: training wrapper and the mask decoding shared by the PyTorch and ONNX runtimes."""

from __future__ import annotations

import csv
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

from solar.baselines.data import make_yolo_layout, subset_name
from solar.eval.select import POOL
from solar.tiling import TILE

PRETRAINED = "yolo26n-seg.pt"
MAX_DET = 300


def train(dataset: Path, out: Path, layout: Path, epochs: int = 40, batch: int = 32, workers: int = 4, seed: int = 0,
          device: str | None = None, limit_train: int | None = None, limit_val: int | None = None,
          max_minutes: float | None = None, on_checkpoint=lambda: None, pretrained: str = PRETRAINED, jitter: float = 0.0,
          ids: list[str] | None = None, epoch_images: int | None = None, extra_ids: list[str] | None = None, pool: Path = POOL,
          stock: bool = False) -> dict:
    """Fine-tune; Ultralytics keeps the epoch with the best val fitness in best.pt. Resumes if interrupted.

    A finished run is extended by calling this again with more ``epochs``. Ultralytics strips the optimizer from last.pt
    when it finishes, so an unstripped copy is kept in weights/resume.pt. The cosine is re-evaluated for the new length.

    ``max_minutes`` is a safety stop checked after each epoch. Pick ``epochs`` to finish before it,
    because a stopped run has not completed its learning-rate schedule.

    ``stock`` leaves every augmentation setting and the learning-rate schedule at the defaults of Ultralytics.
    """
    import torch
    from ultralytics import YOLO

    if stock and jitter:
        raise ValueError("stock augmentation and jitter exclude each other")
    start = time.time()
    out = Path(out).resolve()
    data = make_yolo_layout(dataset, layout, limit_train, limit_val, ids, epoch_images, extra_ids, pool)
    last = out / "weights" / "last.pt"
    full, done = out / "weights" / "resume.pt", out / "summary.json"
    if done.exists():
        old = json.loads(done.read_text())
        if epochs <= old["epochs_requested"] or (old["batch"], old["seed"], old.get("jitter", 0.0), old.get("subset"), old.get("extra"), old.get("stock", False)) != (batch, seed, jitter, subset_name(ids), subset_name(extra_ids), stock):
            raise RuntimeError(f"{out} is finished ({old['epochs_requested']} epochs); more epochs with the same batch, seed, jitter and images extend it")
        ckpt = torch.load(full, map_location="cpu", weights_only=False)
        ckpt["train_args"] |= {"epochs": epochs}
        torch.save(ckpt, last)
        done.rename(out / f"summary_{old['epochs_requested']}.json")
    resume = last.exists()
    model = YOLO(str(last) if resume else pretrained)

    def saved(trainer):
        shutil.copyfile(last, full)
        on_checkpoint()

    model.add_callback("on_model_save", saved)

    def limit_time(trainer):
        done = trainer.epoch - trainer.start_epoch + 1
        elapsed = time.time() - start
        if max_minutes and elapsed * (done + 1) / done > max_minutes * 60 and trainer.epoch + 1 < trainer.epochs:
            print(f"time limit of {max_minutes} min: stopping after epoch {trainer.epoch}", flush=True)
            trainer.stop = True

    model.add_callback("on_fit_epoch_end", limit_time)
    # Ground resolution is kept: no perspective or shear, at most 10% scale. Mosaic crops, it does not shrink.
    # With jitter they are off: they leave grey bands that show the frame of the photo.
    options = {} if stock else dict(
        cos_lr=True, scale=0.0 if jitter else 0.1, translate=0.0 if jitter else 0.1, degrees=0.0, fliplr=0.5, flipud=0.5, hsv_h=0.01, hsv_s=0.3, hsv_v=0.2,
        mosaic=0.5, close_mosaic=max(1, epochs // 8), mixup=0.0, copy_paste=0.0, erasing=0.0)
    if jitter:
        from solar.baselines.yolo_jitter import trainer as jitter_trainer

        options["trainer"] = jitter_trainer(jitter)
    model.train(
        **options,
        data=str(data), resume=resume, epochs=epochs, batch=batch, imgsz=TILE,
        workers=workers, seed=seed, deterministic=True, device=device, project=str(out.parent), name=out.name, exist_ok=True,
        patience=0, plots=False, cache=False,
        nms=False,  # validate and select epochs with the NMS-free head, the one that is deployed
    )
    log = list(csv.DictReader((out / "results.csv").open()))  # a killed epoch appears twice after a resume
    times = [0.0] + [float(r["time"]) for r in log]
    summary = {"seconds": round(time.time() - start), "resumed": resume, "epochs_requested": epochs, "batch": batch, "seed": seed, "jitter": jitter, "subset": subset_name(ids), "extra": subset_name(extra_ids), "stock": stock,
               "n_train": len(list((data.parent / "images/train").iterdir())),
               "n_val": len(list((data.parent / "images/val").iterdir())),
               "val": {k: float(v) for k, v in model.trainer.metrics.items()} if model.trainer.metrics else None,
               "epochs_run": int(log[-1]["epoch"]), "epoch_s": [round(b - a, 1) for a, b in zip(times, times[1:])],
               "device": torch.cuda.get_device_name() if torch.cuda.is_available() and device != "cpu" else "cpu",
               "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 1e6) if torch.cuda.is_available() else None}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    on_checkpoint()
    return summary


def load_network(weights: Path, device: str = "cpu"):
    """The network with its NMS-free head. Recent Ultralytics versions default to the other head plus NMS."""
    from ultralytics import YOLO

    net = YOLO(str(weights)).model.float()
    net.end2end = True
    net.model[-1].max_det = MAX_DET
    if not net.end2end:
        raise RuntimeError(f"{weights} has no NMS-free head")
    return net.fuse().eval().to(device)


def decode(detections: np.ndarray, protos: np.ndarray, conf: float) -> tuple[np.ndarray, list[dict]]:
    """Network output -> (uint16 instance map, instances with scores).

    ``detections`` is (N, 6 + 32): x0, y0, x1, y1 in pixels, score, class, mask coefficients.
    This is the NMS-free (one-to-one) head of YOLO26, so there is no suppression step. As in Ultralytics, a mask is
    coefficients @ prototypes, upsampled bilinearly, positive inside the box. Where instances
    overlap the higher score wins, so dropping all instances below a higher threshold from the
    map gives exactly the map decoded at that threshold.
    """
    inst = np.zeros((TILE, TILE), np.uint16)
    det = detections[detections[:, 4] >= conf]
    det = det[np.argsort(-det[:, 4], kind="stable")]
    c, h, w = protos.shape
    flat = protos.reshape(c, -1)
    out = []
    for d in det:
        x0, y0 = (int(np.clip(np.ceil(v), 0, TILE)) for v in d[:2])
        x1, y1 = (int(np.clip(np.ceil(v), 0, TILE)) for v in d[2:4])  # pixels x with x0 <= x < x1
        if x1 <= x0 or y1 <= y0:
            continue
        low = (d[6:] @ flat).reshape(h, w).astype(np.float32)
        mask = cv2.resize(low, (TILE, TILE), interpolation=cv2.INTER_LINEAR)[y0:y1, x0:x1] > 0
        region = inst[y0:y1, x0:x1]
        free = mask & (region == 0)
        if free.any():
            region[free] = len(out) + 1
            out.append({"k": len(out) + 1, "score": float(d[4]), "bbox": [round(float(v), 1) for v in d[:4]]})
    return inst, out


def filter_instances(inst: np.ndarray, instances: list[dict], conf: float) -> tuple[np.ndarray, list[dict]]:
    """Keep instances with score >= conf. Labels are in descending score order, so they stay 1..n."""
    kept = [i for i in instances if i["score"] >= conf]
    return np.where(inst <= len(kept), inst, 0).astype(np.uint16), kept
