"""Score arms under the protocols of published BDAPPV and Bradbury results and print both side by side.

    evaluate_published.py --arm segformer_b0_ft [--arm ...]

Needs finished test (and, for Bradbury, test_full) predictions, and the BDAPPV masks as files:
<source>/<google|ign>/metadata.csv and <source>/<google|ign>/test/mask/<identifiant>.png.
Skipped with a message when not every official test positive is predicted (sample dataset, --limit): the protocols are defined on all of them.
Writes <root>/results/published_<arm>.json and one table, published_protocols.md, over the given arms.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.eval import contract, published  # noqa: E402
from solar.eval.select import DATASET, RAW, WORK, load_manifest  # noqa: E402

COLUMNS = ("batch_iou", "batch_f1", "iou", "f1", "instance_f1")


def table(rows: list[dict]) -> str:
    lines = ["| data | model | protocol | n | batch-mean IoU | batch-mean F1 | pooled IoU | pooled F1 | instance F1 |", "|" + "---|" * 9]
    for data in dict.fromkeys(r["data"] for r in rows):
        for r in published.PUBLISHED + rows:
            if r["data"] == data:
                values = [f"{r[c]:.3f}" if r.get(c) is not None else "-" for c in COLUMNS]
                lines.append(f"| {data} | {r['model']} | " + " | ".join([r.get("protocol", "published: " + r.get("source", "")), str(r.get("n", "-")), *values]) + " |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--source", type=Path, default=RAW / "BDAPPV" / "extracted", help="made by download_data.py --only extract")
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--root", type=Path, default=WORK)
    ap.add_argument("--no-bradbury", action="store_true")
    args = ap.parse_args()
    manifest, rows = load_manifest(args.dataset), []
    resize = "Masks were resized from 512 to 400 px by nearest neighbour after thresholding, for every arm: prediction files hold no probabilities."
    try:
        for arm in args.arm:
            contract.check_settings(contract.read_arm(arm, args.root), ["test"] + ["test_full"] * (not args.no_bradbury))
            mine = published.report(arm, manifest, args.source, args.dataset, args.root, not args.no_bradbury)
            contract.write_json(args.root / "results" / f"published_{arm}.json", {"arm": arm, "rows": mine, "published": published.PUBLISHED, "notes": [resize, *published.NOTES]})
            rows += mine
    except published.Incomplete as e:
        print(f"SKIPPED the published protocols, nothing written: {e}")
        return
    except FileNotFoundError as e:
        sys.exit(f"error: {e.filename} is missing. The original masks come from: python scripts/download_data.py --only extract")
    except contract.ContractError as e:
        sys.exit(f"error: {e}")
    text = table(rows) + "\n\nNotes:\n\n" + "\n".join(f"- {n}" for n in (resize, *published.NOTES)) + "\n"
    (args.root / "results" / "published_protocols.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
