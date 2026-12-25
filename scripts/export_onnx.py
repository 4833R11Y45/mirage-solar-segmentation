"""Export a fine-tuned checkpoint to fp32 ONNX (1x3x512x512, RGB in [0, 1]) and check it against PyTorch.

Outputs: SegFormer ``logits`` (1, 1, 512, 512); YOLO detections (1, 300, 38) and prototypes (1, 32, 128, 128).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.baselines.data import read_rgb, training_rows  # noqa: E402
from solar.baselines.runtime import Predictor, to_input  # noqa: E402
from solar.baselines.yolo import MAX_DET, load_network  # noqa: E402
from solar.eval.select import DATASET, image_path  # noqa: E402

OPSET = 17


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=("segformer", "yolo"))
    ap.add_argument("--weights", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.kind == "segformer":
        import torch

        from solar.baselines.segformer import load_checkpoint

        net = load_checkpoint(args.weights)
        parameters = sum(p.numel() for p in net.parameters())
        torch.onnx.export(net, (torch.zeros(1, 3, 512, 512),), str(args.out), opset_version=OPSET, dynamo=False,
                          input_names=["images"], output_names=["logits"])
    else:
        from ultralytics import YOLO

        # Export a copy: Ultralytics writes the .onnx next to the .pt.
        copy = args.out.with_suffix(".export.pt")
        shutil.copy(args.weights, copy)
        yolo = YOLO(str(copy))
        parameters = sum(p.numel() for p in load_network(args.weights).parameters())
        made = Path(yolo.export(format="onnx", imgsz=512, opset=OPSET, simplify=True, dynamic=False,
                                nms=False, max_det=MAX_DET, device="cpu"))
        made.replace(args.out)
        copy.unlink()
    onnx.checker.check_model(str(args.out))

    reference, exported = Predictor(args.kind, args.weights, 0.25), Predictor(args.kind, args.out, 0.25)
    rows = training_rows(args.dataset, "val", 12)
    worst, differing = 0.0, 0
    for r in rows.itertuples():
        rgb = read_rgb(image_path(args.dataset, "val", r.sample_id))
        if args.kind == "segformer":
            worst = max(worst, float(np.abs(reference.net(to_input(rgb))[0] - exported.net(to_input(rgb))[0]).max()))
        differing += int((reference(rgb) != exported(rgb)).sum())
    report = {"parameters": parameters, "exported_from": str(args.weights.resolve()), "quantization": "none (fp32)",
              "check_vs_pytorch": {"images": len(rows), "mask_pixels_differing_at_0.25": differing,
                                   "max_abs_logit_difference": worst if args.kind == "segformer" else None}}
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report | {"bytes": args.out.stat().st_size}))


if __name__ == "__main__":
    main()
