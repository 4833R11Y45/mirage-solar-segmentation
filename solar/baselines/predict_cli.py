"""Shared command line of scripts/predict_torch.py and scripts/predict_onnx.py."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from solar.baselines import predict
from solar.eval.select import DATASET, POOL_SPLITS, WORK


def main(doc: str, suffix: str) -> None:
    ap = argparse.ArgumentParser(description=doc)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--kind", required=True, choices=("segformer", "yolo"))
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--split", required=True, choices=("val", "test", "test_full", *POOL_SPLITS), help="val first: it sets the threshold")
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--root", type=Path, default=WORK)
    ap.add_argument("--threads", type=int)
    ap.add_argument("--limit", type=int, help="fixed stratified subset (smoke tests)")
    ap.add_argument("--shift", nargs="?", const="mirror", choices=("mirror", "flat"), help="off-centre BDAPPV tiles (val and test), written as <split>_shift96[_flat]")
    if suffix == ".pt":
        ap.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    args = ap.parse_args()
    if args.weights.suffix != suffix:
        ap.error(f"expected a {suffix} file")
    args.root.mkdir(parents=True, exist_ok=True)
    print(json.dumps(predict.run(describe=describe(args.weights, args.kind), **vars(args))))


def describe(weights: Path, kind: str) -> dict:
    """Parameter count, plus the export and quantization notes stored next to ONNX files."""
    if weights.suffix == ".onnx":
        side = weights.with_suffix(".json")
        return json.loads(side.read_text()) if side.exists() else {}
    if kind == "segformer":
        from solar.baselines.segformer import load_checkpoint

        net = load_checkpoint(weights)
    else:
        from solar.baselines.yolo import load_network

        net = load_network(weights)  # fused, without the unused training head
    return {"parameters": sum(p.numel() for p in net.parameters())}
