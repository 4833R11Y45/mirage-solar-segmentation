"""Predictors: RGB uint8 512x512 tile in, mask out. PyTorch and ONNX Runtime versions of both baselines.

``raw(rgb, conf)`` returns ``(inst, instances)`` for YOLO and a probability map for SegFormer.
``__call__(rgb)`` returns the final boolean mask at ``threshold``; this is what is timed.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from solar.baselines import yolo


def to_input(rgb: np.ndarray) -> np.ndarray:
    return (rgb.transpose(2, 0, 1)[None].astype(np.float32)) / 255.0


class TorchNet:
    def __init__(self, weights: Path, kind: str, device: str, threads: int | None):
        import torch

        if threads:
            torch.set_num_threads(threads)
        self.torch, self.device = torch, device
        if kind == "segformer":
            from solar.baselines.segformer import load_checkpoint

            self.net = load_checkpoint(weights, device)
        else:
            self.net = yolo.load_network(weights, device)

    def __call__(self, x: np.ndarray) -> list[np.ndarray]:
        with self.torch.inference_mode():
            y = self.net(self.torch.from_numpy(x).to(self.device))
            return [t.float().cpu().numpy() for t in _tensors(y, self.torch)]


def _tensors(y, torch) -> list:
    """First tensors of the nested output: [logits] for SegFormer, [detections, prototypes] for YOLO."""
    if isinstance(y, torch.Tensor):
        return [y]
    detections, protos = y[0]  # eval mode returns ((detections, prototypes), raw head outputs)
    return [detections, protos]


class OrtNet:
    def __init__(self, weights: Path, threads: int | None):
        import onnxruntime as ort

        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads or os.cpu_count()
        opt.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(weights), opt, providers=["CPUExecutionProvider"])
        self.name = self.session.get_inputs()[0].name

    def __call__(self, x: np.ndarray) -> list[np.ndarray]:
        return self.session.run(None, {self.name: x})


class Predictor:
    """kind: "segformer" or "yolo"; the runtime follows from the weights' suffix (.pt or .onnx)."""

    def __init__(self, kind: str, weights: str | Path, threshold: float | None = None, device: str = "cpu", threads: int | None = None):
        if kind not in ("segformer", "yolo"):
            raise ValueError(kind)
        self.kind, self.threshold = kind, threshold
        self.net = OrtNet(weights, threads) if str(weights).endswith(".onnx") else TorchNet(weights, kind, device, threads)

    def raw(self, rgb: np.ndarray, conf: float = 0.01):
        out = self.net(to_input(rgb))
        if self.kind == "segformer":
            return 1 / (1 + np.exp(-np.clip(out[0][0, 0], -30, 30)))
        return yolo.decode(out[0][0], out[1][0], conf)

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        if self.threshold is None:
            raise ValueError("no threshold")
        if self.kind == "segformer":
            logit = np.log(self.threshold / (1 - self.threshold))
            return self.net(to_input(rgb))[0][0, 0] >= logit
        return self.raw(rgb, self.threshold)[0] > 0


def make(threads: int | None = None, **kwargs) -> Predictor:
    """Factory named in arm.json, used by scripts/bench_cpu.py."""
    return Predictor(threads=threads, **kwargs)
