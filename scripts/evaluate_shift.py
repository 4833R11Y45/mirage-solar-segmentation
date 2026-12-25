"""Off-centre test on BDAPPV: IoU on the original tiles against tiles moved by 96 px (solar/eval/shift.py).

    predict_onnx.py --arm X ... --split test --shift      # or modal_predict.py / predict_torch.py with --shift
    evaluate_shift.py --arm X --split test

Needs the ordinary predictions of the split too. Writes <root>/results/<arm>__<split>_shift96.json; compare.py shows it.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.eval import contract, shift  # noqa: E402
from solar.eval.select import DATASET, WORK, load_manifest  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--split", default="test", choices=shift.SPLITS)
    ap.add_argument("--fill", default="mirror", choices=shift.FILLS, help="flat is a diagnostic: the photo frame stays visible")
    ap.add_argument("--root", type=Path, default=WORK)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    name = shift.split_name(args.split, args.fill)
    try:
        arm = contract.read_arm(args.arm, args.root)
        contract.check_settings(arm, [args.split, name])
        scores = shift.score_shift(args.arm, args.split, load_manifest(args.dataset), args.dataset, args.root, args.limit, fill=args.fill)
    except contract.ContractError as e:
        sys.exit(f"error: {e}")
    result = {"arm": args.arm, "split": args.split, "offset_px": shift.OFFSET, "fill": args.fill, "subset": args.limit is not None,
              "weights_sha256": arm.get("weights_sha256"), "by_source": scores}
    contract.write_json(args.root / "results" / f"{args.arm}__{name}.json", result)
    print(json.dumps(result))
