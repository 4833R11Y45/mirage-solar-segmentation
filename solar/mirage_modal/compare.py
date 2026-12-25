"""Compare two prediction folders of one arm and split, row by row; latency and the "where" and "host" marks are ignored.

    python -m solar.mirage_modal.compare <local>/<arm>/<split> <modal>/<arm>/<split> [--json out.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def lines(folder):
    out = {}
    for line in (folder / "meta.jsonl").read_text().split("\n"):
        try:
            m = json.loads(line)
        except ValueError:  # the last line of a run in progress
            continue
        out[m["sample_id"]] = m
    return out


def answer(m):
    return {k: v for k, v in m["extra"].items() if k not in ("where", "host")}


def pixels(path):
    return np.asarray(Image.open(path)) if path.exists() else None


def same(a, b):
    return (a is None and b is None) or (a is not None and b is not None and a.dtype == b.dtype and np.array_equal(a, b))


def compare(a, b):
    left, right = lines(a), lines(b)
    ids = sorted(set(left) & set(right))
    out = {"rows": len(ids), "with_instances": 0, "mask_differs": [], "mask_png_bytes_differ": 0, "inst_differs": [], "instances_differ": [],
           "answer_differs": [], "pixels_differing": 0, "min_iou": 1.0,
           "answers_equal_by_host": {}}
    inter = union = 0
    for i in ids:
        x, y = left[i], right[i]
        out["with_instances"] += bool(x["instances"])
        p, q = a / f"{i}.png", b / f"{i}.png"
        if p.read_bytes() != q.read_bytes():
            out["mask_png_bytes_differ"] += 1
        m, n = pixels(p), pixels(q)
        both, either = int(((m > 0) & (n > 0)).sum()), int(((m > 0) | (n > 0)).sum())
        inter, union = inter + both, union + either
        if not same(m, n):
            out["mask_differs"].append(i)
            out["pixels_differing"] += int((m != n).sum())
            out["min_iou"] = min(out["min_iou"], both / max(1, either))
        if not same(pixels(a / f"{i}.inst.png"), pixels(b / f"{i}.inst.png")):
            out["inst_differs"].append(i)
        if x["instances"] != y["instances"]:
            out["instances_differ"].append(i)
        tally = out["answers_equal_by_host"].setdefault(y["extra"].get("host", "local"), [0, 0])
        tally[answer(x) != answer(y)] += 1
        if answer(x) != answer(y):
            out["answer_differs"].append(i)
    out["pooled_iou_between_runs"] = inter / max(1, union)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    p.add_argument("--json", type=Path)
    args = p.parse_args()
    result = compare(args.a, args.b)
    if args.json:
        args.json.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: (f"{len(v)} e.g. {v[:3]}" if isinstance(v, list) else v) for k, v in result.items()}, indent=1))


if __name__ == "__main__":
    main()
