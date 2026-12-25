"""SegFormer-B0 with one foreground logit: model, loss and training loop."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from solar.baselines.data import SegmentationData, subset_name

# ADE20K-fine-tuned rather than nvidia/mit-b0: same encoder and licence, but the MLP decoder is
# pretrained too, so only the final 1x1 classifier starts from random weights.
PRETRAINED = "nvidia/segformer-b0-finetuned-ade-512-512"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Segformer(nn.Module):
    """RGB in [0, 1], NCHW -> panel logits at input resolution, N x 1 x H x W."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from transformers import SegformerConfig, SegformerForSemanticSegmentation

        if pretrained:
            self.net = SegformerForSemanticSegmentation.from_pretrained(PRETRAINED, num_labels=1, ignore_mismatched_sizes=True)
        else:  # B0 sizes are the config defaults except the decoder width
            self.net = SegformerForSemanticSegmentation(SegformerConfig(num_labels=1, decoder_hidden_size=256))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        logits = self.net(pixel_values=(x - self.mean) / self.std).logits
        return F.interpolate(logits, scale_factor=4.0, mode="bilinear", align_corners=False)


def load_checkpoint(path: Path, device: str = "cpu") -> Segformer:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = Segformer(pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.eval().to(device)


def bce_dice(logits, target, valid):
    """BCE + soft Dice over the batch, both on valid pixels only. Dice counters the ~1% panel share."""
    logits, target, valid = logits.float()[:, 0], target.float(), valid.float()
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid).sum() / valid.sum().clamp(min=1)
    p = torch.sigmoid(logits) * valid
    return bce + 1 - (2 * (p * target).sum() + 1) / (p.sum() + target.sum() + 1)


def _loader(data, batch, workers, train, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return torch.utils.data.DataLoader(data, batch, shuffle=train, drop_last=train, num_workers=workers, generator=g,
                                       pin_memory=torch.cuda.is_available(), persistent_workers=False)


@torch.no_grad()
def validate(model, loader, device, amp) -> dict:
    """Pixel IoU at probability 0.5, micro and per source."""
    model.eval()
    counts = []
    for x, y, v in loader:
        x, y, v = x.to(device), y.to(device).bool(), v.to(device).bool()
        with torch.autocast(device, enabled=amp):
            pred = model(x.float() / 255)[:, 0] > 0
        pred &= v
        counts.append(torch.stack([(pred & y).sum((1, 2)), (pred & ~y).sum((1, 2)), (~pred & y).sum((1, 2))], 1).cpu())
    c = torch.cat(counts).numpy()
    src = loader.dataset.rows["source"].to_numpy()
    iou = lambda s: float(s[0] / max(s.sum(), 1))  # noqa: E731
    return {"val_iou": iou(c.sum(0)), **{f"val_iou_{s}": iou(c[src == s].sum(0)) for s in sorted(set(src))}}


def train(dataset: Path, out: Path, epochs: int = 12, batch: int = 16, lr: float = 1e-4, workers: int = 4, seed: int = 0,
          device: str | None = None, limit_train: int | None = None, limit_val: int | None = None,
          max_minutes: float | None = None, on_checkpoint=lambda: None, jitter: float = 0.0,
          ids: list[str] | None = None, epoch_images: int | None = None) -> dict:
    """Train, keep the epoch with the best val IoU in best.pt. Resumes from last.pt if it exists.

    A finished run is extended by calling this again with more ``epochs``: weights and optimizer state carry on and the
    cosine is re-evaluated for the new length, so the learning rate jumps up to where a run of that length would be.

    ``max_minutes`` stops after the first epoch that would not leave time for another one.
    ``on_checkpoint`` runs after every epoch (Modal: commit the volume).
    """
    start = time.time()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    amp = device == "cuda"
    random.seed(seed), np.random.seed(seed), torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    data = SegmentationData(dataset, "train", limit_train, train=True, seed=seed, jitter=jitter, ids=ids, epoch_images=epoch_images)
    val = _loader(SegmentationData(dataset, "val", limit_val), batch, workers, False, seed)
    steps = len(data) // batch
    if steps == 0:
        raise ValueError(f"{len(data)} training images is less than one batch of {batch}")
    config = {"epochs": epochs, "batch": batch, "lr": lr, "seed": seed, "n_train": len(data), "n_val": len(val.dataset),
              "pretrained": PRETRAINED, "jitter": jitter, "subset": subset_name(ids)}
    model = Segformer().to(device)
    head = [p for n, p in model.named_parameters() if "decode_head" in n]
    body = [p for n, p in model.named_parameters() if "decode_head" not in n]
    opt = torch.optim.AdamW([{"params": body, "lr": lr}, {"params": head, "lr": 10 * lr}], weight_decay=0.01)
    total, warm = steps * epochs, max(1, min(500, steps * epochs // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(1.0, i / total))) + 0.01))
    scaler = torch.amp.GradScaler(device, enabled=amp)
    history, best, first, spent, clock0 = [], -1.0, 0, 0.0, 0.0  # clock0: seconds spent before the last extension
    last = out / "last.pt"
    if last.exists():
        s = torch.load(last, map_location="cpu", weights_only=False)
        old = {"jitter": 0.0, "subset": None} | s["config"]  # runs made before the option existed
        if old | {"epochs": epochs} != config or epochs < old["epochs"]:
            raise RuntimeError(f"{last} was made with other settings: {old}")
        model.load_state_dict(s["model"]), opt.load_state_dict(s["opt"]), sched.load_state_dict(s["sched"])
        scaler.load_state_dict(s["scaler"])
        history, best, first, spent = s["history"], s["best"], s["epoch"] + 1, s["seconds"]
        clock0 = spent if epochs > old["epochs"] else s.get("clock0", 0.0)
        print(f"resuming at epoch {first} of {epochs}", flush=True)
        if first >= epochs:
            raise RuntimeError(f"{out} already has all {epochs} epochs; ask for more to extend it")
        if (out / "summary.json").exists():  # extending: the run counts as unfinished again
            (out / "summary.json").rename(out / f"summary_{old['epochs']}.json")

    stopped, epoch_times = "all epochs done", []
    for epoch in range(first, epochs):
        t0 = time.time()
        data.epoch = epoch
        model.train()
        loss_sum = torch.zeros((), device=device)
        for x, y, v in _loader(data, batch, workers, True, seed * 1000 + epoch):
            x, y, v = (t.to(device, non_blocking=True) for t in (x, y, v))
            with torch.autocast(device, enabled=amp):
                logits = model(x.float() / 255)
            loss = bce_dice(logits, y, v)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            loss_sum += loss.detach()
        t1 = time.time()
        rec = {"epoch": epoch, "loss": loss_sum.item() / steps, **validate(model, val, device, amp),
               "lr": sched.get_last_lr()[0], "train_s": round(t1 - t0, 1), "val_s": round(time.time() - t1, 1),
               "images_per_s": round(steps * batch / (t1 - t0), 1)}
        if not math.isfinite(rec["loss"]):
            raise RuntimeError(f"loss is {rec['loss']} in epoch {epoch}")
        history.append(rec)
        print(json.dumps(rec), flush=True)
        if rec["val_iou"] > best:
            best = rec["val_iou"]
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": rec}, out / "best.pt")
        epoch_times.append(time.time() - t0)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "scaler": scaler.state_dict(), "history": history, "best": best, "epoch": epoch, "config": config, "clock0": clock0,
                    "seconds": spent + time.time() - start}, out / "last.pt.tmp")
        (out / "last.pt.tmp").replace(last)
        on_checkpoint()
        if max_minutes and (spent - clock0 + time.time() - start + 1.1 * max(epoch_times)) > max_minutes * 60 and epoch + 1 < epochs:
            stopped = f"time limit of {max_minutes} min after epoch {epoch}"
            break
    summary = {"config": config, "best_val_iou": best, "best_epoch": max(history, key=lambda r: r["val_iou"])["epoch"],
               "stopped": stopped, "epoch_s": [round(r["train_s"] + r["val_s"], 1) for r in history], "seconds": round(spent + time.time() - start), "history": history,
               "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
               "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 1e6) if device == "cuda" else None}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    on_checkpoint()
    return summary
