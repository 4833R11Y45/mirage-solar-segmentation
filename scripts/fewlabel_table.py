"""Few-label experiment: test scores of all models by number of training images, and paired differences at each size.

    fewlabel_table.py            # reads <root>/results/<arm>__test.json, writes <root>/results/fewlabel__test.md and .csv

Arms: <model>_n100, _n500, _n2500 and the full-data runs. Arms without a score are listed as not run.
"""
import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.eval import metrics  # noqa: E402
from solar.eval.select import SOURCES, WORK  # noqa: E402

SIZES = (100, 500, 2500)
MODELS = {"SegFormer-B0": ("segformer_b0", "segformer_b0_jit_onnx_fp32"), "YOLO26n-seg": ("yolo26n_seg", "yolo26n_seg_jit_onnx_fp32"),
          "Mirage": ("mirage", "mirage_ft"), "Mirage, detector only (JAX)": ("mirage_jax", "mirage_ft_jax")}
ALL = 39546
HEAD = ["training images", "model", "arm", "IoU (95% interval)", "Google", "IGN", "Bradbury", "GeoTIFFs, IoU", "instance F1", "val IoU"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=WORK)
    res = ap.parse_args().root / "results"
    load = lambda arm, split: json.loads(p.read_text()) if (p := res / f"{arm}__{split}.json").exists() else None  # noqa: E731
    rows, diffs, hashes = [], [], set()
    for n in (*SIZES, ALL):
        boots = {}
        for model, (stem, full) in MODELS.items():
            arm = full if n == ALL else f"{stem}_n{n}"
            r, v = load(arm, "test"), load(arm, "val")
            if r is None:
                rows.append([f"{n:,}", model, f"`{arm}`", "not run", *[""] * 6])
                continue
            assert not r["subset"] and r.get("stitched"), f"{arm}: needs all test tiles and the GeoTIFFs"
            hashes.add((r["truth_hash"], r["stitched"]["truth_hash"]))
            pixel, (lo, hi) = r["micro"]["pixel"], r["ci95"]["images"]["micro_iou"]
            numbers = [*(r["by_source"][s]["pixel"]["iou"] for s in SOURCES), r["stitched"]["overall"]["iou"], r["micro"]["instance"]["f1"]]
            rows.append([f"{n:,}", model, f"`{arm}`", f"{pixel['iou']:.3f} ({lo:.3f}-{hi:.3f})", *(f"{x:.3f}" for x in numbers),
                         f"{v['micro']['pixel']['iou']:.3f}" if v else ""])
            boots[model] = metrics.bootstrap(pd.read_csv(res / f"{arm}__test.per_image.csv", dtype={"sample_id": str, "origin_id": str}), cluster="origin_id")
        for a, b in combinations(boots, 2):
            cell = lambda m: "{:+.3f} to {:+.3f}".format(*metrics.interval(boots[a][m] - boots[b][m]))  # noqa: E731
            diffs.append([f"{n:,}", f"{a} minus {b}", cell("micro_iou"), cell("macro_iou"), cell("micro_instance_f1")])
    assert len(hashes) == 1, "arms were scored on different labels; rerun evaluate.py"
    table = lambda head, body: "\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *body])  # noqa: E731
    text = f"""# Few labelled images: scores on test (7,789 images)

{table(HEAD, rows)}

- The training sets are nested (100 inside 500 inside 2,500), drawn with seed 0 in the source and panel proportions of the full training set (`scripts/make_fewlabel_splits.py`).
- SegFormer-B0 and YOLO26n-seg: same recipe as the full runs with jitter 0.7, but the same number of steps at every size (3,120 at batch 32 and 3,925 at batch 64), fixed
  before any result was seen. The full runs have 49,400 and 61,800 steps, so the step from 2,500 to {ALL:,} images also contains longer training.
- Mirage: same recipe as the full run, 4,000 steps at batch 16 for every size with the encoder moving from step 860, also fixed before any result was seen. The full run has 14,000 steps.
  The last weights are used, and only the score cut-off is chosen on val. The form with decoder and CPU engine was made for 2,500 images only.
- YOLO26n-seg: Ultralytics chooses the optimiser by run length, AdamW for these short runs and MuSGD for the full run.
- Thresholds, and for the two baselines the epoch, are chosen on the full val split (7,855 images), which is much larger than the small training sets: with few labels in reality there would be no such val split.
- One subset and one seed per size. The intervals cover the choice of test images, not the choice of training images.
- IoU is pooled over all pixels. GeoTIFFs: 12 complete Bradbury images.

## Differences between models at each size, 95% interval

Paired bootstrap over installations / GeoTIFFs. An interval that excludes 0 is a real difference between these trained models on this test set.

{table(["training images", "difference", "IoU", "IoU, mean of sources", "instance F1"], diffs)}
"""
    (res / "fewlabel__test.md").write_text(text)
    pd.DataFrame(rows, columns=HEAD).to_csv(res / "fewlabel__test.csv", index=False)
    print(text)


if __name__ == "__main__":
    main()
