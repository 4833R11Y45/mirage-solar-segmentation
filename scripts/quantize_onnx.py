"""Quantize an fp32 ONNX model several ways, score each on val, and keep the best one.

Static int8 is calibrated on ``train`` images only. The variant is chosen on ``val`` pixel F1, each
at its own best threshold: the first of (all static, static without the output tail, static Conv/MatMul
only, dynamic) that loses at most ``--tolerance`` F1 to fp32 becomes ``--out``, or the best one if none does. Variants after it are not scored
unless ``--all-variants`` is given. All numbers, including failures, are written next to ``--out``.

Most of the time goes into scoring ``--val`` images per model. A barely trained YOLO is slower, because it returns many uncertain masks.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.baselines.data import read_rgb, training_rows  # noqa: E402
from solar.baselines.predict import GRID, ThresholdSearch, levels  # noqa: E402
from solar.baselines.runtime import Predictor, to_input  # noqa: E402
from solar.eval import contract  # noqa: E402
from solar.eval.select import DATASET, image_path  # noqa: E402


class TrainImages:
    """Calibration reader for onnxruntime."""

    def __init__(self, dataset: Path, name: str, n: int):
        self.paths = [image_path(dataset, "train", s) for s in training_rows(dataset, "train", n)["sample_id"]]
        self.name, self.it = name, iter(self.paths)

    def get_next(self):
        path = next(self.it, None)
        return None if path is None else {self.name: to_input(read_rgb(path))}

    def rewind(self):
        self.it = iter(self.paths)


def after_last_conv(model: onnx.ModelProto) -> list[str]:
    """Nodes that depend on no further Conv: box decoding, top-k, concatenation, final upsampling.

    There, values of very different range (pixel coordinates and scores) share one tensor, which a
    single int8 scale cannot hold.
    """
    consumers: dict[str, list] = {}
    for n in model.graph.node:
        for i in n.input:
            consumers.setdefault(i, []).append(n)
    leads: dict[str, bool] = {}
    for n in reversed(model.graph.node):  # topological order
        below = [c for o in n.output for c in consumers.get(o, [])]
        leads[n.name] = any(c.op_type in ("Conv", "ConvTranspose") or leads[c.name] for c in below)
    return [n.name for n in model.graph.node if not leads[n.name] and n.op_type not in ("Conv", "ConvTranspose")]


def make_variants(fp32: Path, dataset: Path, folder: Path, n_calib: int, log: dict) -> dict[str, Path]:
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_dynamic, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    prepared = folder / "prepared.onnx"
    quant_pre_process(str(fp32), str(prepared), skip_symbolic_shape=True)
    model = onnx.load(prepared)
    names = [n.name for n in model.graph.node]
    if len(set(names)) != len(names) or "" in names:
        raise RuntimeError("quantization needs unique node names")
    tail, name = after_last_conv(model), model.graph.input[0].name
    # 7-bit weights: with 8 bits, x86 CPUs without VNNI overflow 16-bit sums and return different masks than newer ones.
    static = dict(quant_format=QuantFormat.QDQ, per_channel=True, reduce_range=True, activation_type=QuantType.QUInt8,
                  weight_type=QuantType.QInt8, calibrate_method=CalibrationMethod.MinMax)
    recipes = {
        "static_int8_all": lambda out: quantize_static(prepared, out, TrainImages(dataset, name, n_calib), **static),
        "static_int8_no_tail": lambda out: quantize_static(prepared, out, TrainImages(dataset, name, n_calib),
                                                           nodes_to_exclude=tail, **static),
        "static_int8_conv_matmul": lambda out: quantize_static(
            prepared, out, TrainImages(dataset, name, n_calib), op_types_to_quantize=["Conv", "MatMul", "Gemm"],
            nodes_to_exclude=tail, **static),
        "dynamic_int8": lambda out: quantize_dynamic(prepared, out, weight_type=QuantType.QUInt8,
                                                     op_types_to_quantize=["Conv", "MatMul", "Gemm"], nodes_to_exclude=tail),
    }
    made = {}
    for variant, build in recipes.items():
        path = folder / f"{variant}.onnx"
        try:
            build(path)
            made[variant] = path
        except Exception as e:  # recorded, not hidden: the report lists every recipe that failed
            log[variant] = {"failed": f"{type(e).__name__}: {str(e)[:300]}"}
    log["tail_nodes_excluded"] = len(tail)
    return made


def val_f1(kind: str, path: Path, dataset: Path, n_val: int) -> dict:
    predictor, search, times = Predictor(kind, path), ThresholdSearch(), []
    import time

    import numpy as np

    for r in training_rows(dataset, "val", n_val).itertuples():
        rgb = read_rgb(image_path(dataset, "val", r.sample_id))
        gt = contract.read_mask(dataset / "masks" / "val" / f"{r.sample_id}.png")
        t = time.perf_counter()
        raw = predictor.raw(rgb, GRID[0])
        times.append(time.perf_counter() - t)
        if kind == "yolo":
            level = levels(np.array([0.0] + [i["score"] for i in raw[1]]))[raw[0]]
        else:
            level = levels(raw)
        search.add(level, gt, int(r.valid_w), int(r.valid_h))
    threshold, f1 = search.best()
    return {"val_pixel_f1": f1, "threshold": threshold, "bytes": path.stat().st_size,
            "median_ms_unreliable": round(1000 * float(np.median(times)), 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", required=True, choices=("segformer", "yolo"))
    ap.add_argument("--fp32", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--calibration", type=int, default=128, help="train images")
    ap.add_argument("--val", type=int, default=600, help="val images used to choose the variant")
    ap.add_argument("--tolerance", type=float, default=0.02)
    ap.add_argument("--all-variants", action="store_true", help="score every variant, also those after the chosen one")
    args = ap.parse_args()
    folder = args.out.parent / f"{args.out.stem}_variants"
    folder.mkdir(parents=True, exist_ok=True)
    log: dict = {}
    made = make_variants(args.fp32, args.dataset, folder, args.calibration, log)
    base, found = val_f1(args.kind, args.fp32, args.dataset, args.val), False
    print(f"fp32: val F1 {base['val_pixel_f1']:.4f}", flush=True)
    for variant, path in made.items():
        if found and not args.all_variants:
            log[variant] = {"not_scored": "an earlier variant was within the tolerance"}
            continue
        try:
            log[variant] = val_f1(args.kind, path, args.dataset, args.val)
            found |= log[variant]["val_pixel_f1"] >= base["val_pixel_f1"] - args.tolerance
            print(f"{variant}: val F1 {log[variant]['val_pixel_f1']:.4f}", flush=True)
        except Exception as e:
            log[variant] = {"failed": f"does not run: {type(e).__name__}: {str(e)[:300]}"}
    scored = {k: v["val_pixel_f1"] for k, v in log.items() if isinstance(v, dict) and "val_pixel_f1" in v}
    if not scored:
        sys.exit(f"no quantized variant works: {json.dumps(log, indent=1)}")
    good = [k for k in made if scored.get(k, -1.0) >= base["val_pixel_f1"] - args.tolerance]
    chosen = good[0] if good else max(scored, key=scored.get)  # recipes are listed from most to least quantized
    shutil.copy(folder / f"{chosen}.onnx", args.out)
    side = args.fp32.with_suffix(".json")
    report = {"parameters": json.loads(side.read_text())["parameters"] if side.exists() else None,
              "exported_from": str(args.fp32.resolve()), "quantization": chosen,
              "quantization_report": {"calibration_images_from_train": args.calibration, "val_images": args.val,
                                      "tolerance_f1": args.tolerance, "fp32": base, "variants": log}}
    args.out.with_suffix(".json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report["quantization_report"] | {"chosen": chosen}, indent=1))


if __name__ == "__main__":
    main()
