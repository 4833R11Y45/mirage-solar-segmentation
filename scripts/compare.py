"""One table over all scored arms, as CSV and Markdown, plus paired differences to a reference arm.

    compare.py --split test [--reference segformer_b0_ft] [--arms a,b,c]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.eval import metrics  # noqa: E402
from solar.eval.select import SOURCES, WORK  # noqa: E402
from solar.eval.shift import FILLS, split_name  # noqa: E402


NOTES = """
Notes:

- `iou_bradbury` is on tiles that are about 50% positive by construction (11.6% in the full Bradbury set).
  The `bradbury_full_*` columns score every tile of 12 complete GeoTIFFs and are the realistic-prevalence numbers.
- `offcentre_*`: the same BDAPPV tiles moved by 96 px, to compare with `iou_bdappv_*`. BDAPPV photos are centred on the installation, so a large
  drop means the model relies on the position. Some content leaves the tile and some is mirrored, so a small drop is expected.
- Every arm, YOLO included, is scored against the PNG masks, not against YOLO labels.
- Label noise: byte-identical BDAPPV photos had different masks in 20 groups; the dataset now gives them the union
  (`mask_merged`). 45 test samples are still duplicate photos of other test samples. IGN rows without a mask whose Google twin has one are excluded.
"""


def dig(d, *keys):
    for k in keys:
        d = d.get(k) if isinstance(d, dict) else None
    return d


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def row(root: Path, r: dict) -> dict:
    arm = load(root / "preds" / r["arm"] / "arm.json")
    cpu, web = load(root / "bench" / f"cpu__{r['arm']}.json"), load(root / "bench" / f"browser__{r['arm']}.json")
    moved = load(root / "results" / f"{r['arm']}__{split_name(r['split'])}.json")
    if moved and (moved["weights_sha256"], moved["subset"]) != (r["weights_sha256"], r["subset"]):
        sys.exit(f"{r['arm']}: the off-centre score belongs to other weights or images; rerun evaluate_shift.py")
    ci = dig(r, "ci95", "images", "micro_iou") or [None, None]
    out = {
        "arm": r["arm"], "label": arm.get("label", ""), "images": r["n_images"], "params": arm.get("parameters"), "file_mb": None,
        "iou": dig(r, "micro", "pixel", "iou"), "iou_lo": ci[0], "iou_hi": ci[1],
        "f1": dig(r, "micro", "pixel", "f1"), "macro_iou": dig(r, "macro", "pixel", "iou"),
        **{f"iou_{s}": dig(r, "by_source", s, "pixel", "iou") for s in SOURCES},
        **{f"offcentre_{s.removeprefix('bdappv_')}": dig(moved, "by_source", s, "off_centre_iou") for s in SOURCES[:2]},
        "presence_f1": dig(r, "micro", "presence", "f1"), "presence_fpr": dig(r, "micro", "presence", "false_positive_rate"),
        "instance_f1": dig(r, "micro", "instance", "f1"), "instance_cc_f1": dig(r, "micro", "instance_cc", "f1"),
        "count_mae": dig(r, "micro", "instance", "count_mae"), "bradbury_full_scored": "yes" if r.get("stitched") else "NOT SCORED",
        **{f"bradbury_full_{m}": dig(r, "stitched", "overall", m) for m in ("iou", "precision", "recall")},
        "bradbury_full_tile_fpr": dig(r, "stitched", "tile_presence", "false_positive_rate"),
        "cpu_1t_ms": dig(cpu, "one_thread", "median_ms"), "cpu_all_ms": dig(cpu, "all_threads", "median_ms"),
        "timing_on_idle_machine": None if not (cpu or web) else "yes" if all(b["reliable"] for b in (cpu, web) if b) else "NO",
        "wasm_1t_ms": dig(web, "threads_1", "median_ms"), "wasm_mt_ms": dig(web, "threads_multi", "median_ms"),
    }
    size = arm.get("file_bytes") or arm.get("size_bytes")
    if size:
        out["file_mb"] = size / 1e6
    return out


def off_centre(root: Path, split: str, arms: list[str]) -> str:
    """Diagnostic table: BDAPPV IoU on the original tiles and on tiles moved by 96 px, with mirrored and with black borders."""
    rows = []
    for arm in arms:
        moved = {f: load(root / "results" / f"{arm}__{split_name(split, f)}.json") for f in FILLS}
        if any(moved.values()):
            cells = {"arm": arm}
            for s in SOURCES[:2]:
                short = s.removeprefix("bdappv_")
                cells[f"{short}_centred"] = next(dig(m, "by_source", s, "centred_iou") for m in moved.values() if m)
                cells |= {f"{short}_{f}": dig(m, "by_source", s, "off_centre_iou") for f, m in moved.items()}
            rows.append(cells)
    if not rows:
        return ""
    return ("\n## Off-centre test (BDAPPV, IoU)\n\n`mirror`: tile moved by 96 px, border mirrored. `flat`: same, border black, so the frame of the photo stays visible. "
            "High on `flat` and low on `mirror` means that the model finds the middle of the photo, not only the panel.\n\n" + markdown(pd.DataFrame(rows)) + "\n")


def markdown(df: pd.DataFrame) -> str:
    def cell(v, c):
        if v is None or (isinstance(v, float) and v != v):
            return "n/a"
        if isinstance(v, str):
            return v
        if c in ("params", "images"):
            return f"{int(v):,}"
        return f"{v:.1f}" if c.endswith("_ms") or c == "file_mb" else f"{v:.3f}"

    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(cell(v, c) for c, v in zip(df.columns, r)) + " |" for r in df.astype(object).values]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--root", type=Path, default=WORK)
    ap.add_argument("--arms", help="comma separated; default: every scored arm")
    ap.add_argument("--reference", help="arm for the paired differences; default: the best one")
    args = ap.parse_args()
    res = args.root / "results"
    names = args.arms.split(",") if args.arms else sorted(p.name[: -len(f"__{args.split}.json")] for p in res.glob(f"*__{args.split}.json"))
    if not names:
        sys.exit(f"no results for {args.split} in {res}")
    results = [json.loads((res / f"{n}__{args.split}.json").read_text()) for n in names]
    if len({r["truth_hash"] for r in results}) != 1:
        sys.exit("arms were scored on different images or labels; rerun evaluate.py: " + ", ".join(f"{r['arm']}={r['n_images']}/{r['truth_hash']}" for r in results))
    if len({r["stitched"]["truth_hash"] for r in results if r.get("stitched")}) > 1:
        sys.exit("arms were scored on different test_full labels; rerun evaluate.py")
    table = pd.DataFrame([row(args.root, r) for r in results]).sort_values("iou", ascending=False)
    ref = args.reference or table["arm"].iloc[0]

    boots = {}
    for n in names:
        per_image = pd.read_csv(res / f"{n}__{args.split}.per_image.csv", dtype={"sample_id": str, "origin_id": str})
        boots[n] = metrics.bootstrap(per_image, cluster="origin_id")
    diffs = []
    for n in table["arm"]:
        if n != ref:
            d = {"arm": n, "minus": ref}
            for m in ("micro_iou", "macro_iou", "micro_f1", "micro_instance_f1"):
                lo, hi = metrics.interval(boots[n][m] - boots[ref][m]) or (None, None)
                d |= {f"{m}_diff_lo": lo, f"{m}_diff_hi": hi}
            diffs.append(d)

    stem = res / f"comparison__{args.split}"
    table.to_csv(stem.with_suffix(".csv"), index=False)
    text = f"# Arms on {args.split} ({results[0]['n_images']} images{', SUBSET' if results[0]['subset'] else ''})\n\n"
    text += markdown(table) + "\n\nIoU, F1, precision and recall are over all pixels; `iou_lo`/`iou_hi` is the 95% bootstrap interval over images.\n"
    text += NOTES
    if diffs:
        diffs = pd.DataFrame(diffs)
        diffs.to_csv(res / f"comparison__{args.split}__paired.csv", index=False)
        text += (f"\n## Difference to `{ref}`, 95% interval\n\nPaired bootstrap over installations / GeoTIFFs. "
                 "An interval that excludes 0 is a real difference on this test set.\n\n" + markdown(diffs) + "\n")
    text += off_centre(args.root, args.split, list(table["arm"]))
    stem.with_suffix(".md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
