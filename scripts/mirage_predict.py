"""Run a Mirage .cact over a solar512 split with the native engine and write the prediction contract.

  python scripts/mirage_predict.py --arm mirage_base --split val --weights <x.cact>

Output: <out>/<arm>/<split>/<sample_id>.png, <sample_id>.inst.png (only when there are instances), meta.jsonl; <out>/<arm>/arm.json.
Semantic mask = union of the bitmap masks of the objects chosen by --rule (see solar/mirage/decode.py), duplicate boxes removed.
Resumable: ids already in meta.jsonl are skipped. Several --shard processes can share a directory.
"""
import argparse, json, os, sys, time
os.environ["CACTUS_TELEMETRY"] = "0"
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from solar.eval.shift import shift_rows, shifted, split_name
from solar.mirage.data import PROJECT_WORK, ROOT, eval_rows, image, val_subsets
from solar.mirage.decode import SOLAR_NAME, select, slim, to_maps


def parameters(weights):
    """Values stored in the deployed archive's float and 2/4-bit tensors (the training checkpoint has 2.8M more, unused at inference)."""
    from cactus.model.export import CQ, FP16, FP32
    from solar.mirage.cact import records
    return sum(int(np.prod(r["shape"], dtype=np.int64)) for r in records(open(weights, "rb").read()) if r["dtype"] in (FP16, FP32, CQ))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True); p.add_argument("--split", required=True, choices=["val", "test", "test_full"])
    p.add_argument("--weights", required=True); p.add_argument("--subset", choices=["report", "tune"], help="val only")
    p.add_argument("--shift", action="store_true", help="off-centre test: BDAPPV tiles moved by solar.eval.shift, written as split <split>_shift96")
    p.add_argument("--rule", default="names", choices=["names", "all"]); p.add_argument("--min-score", type=float, default=0.0)
    p.add_argument("--conf", type=float); p.add_argument("--max-objects", type=int)
    p.add_argument("--keywords", nargs="*"); p.add_argument("--threads", type=int, default=4)
    p.add_argument("--shard", default="0/1"); p.add_argument("--limit", type=int, help="fixed stratified subset of this size, the one evaluate.py --limit scores (quick try-out)")
    p.add_argument("--out", default=str(PROJECT_WORK / "preds")); p.add_argument("--note", default="", help="how thresholds/settings were chosen")
    p.add_argument("--raw", action="store_true", help="also keep full answers with masks in raw.jsonl")
    a = p.parse_args()
    import cactus
    from cactus.agent import fetch, runtime
    runtime.set_threads(a.threads)
    settings = {"mask_format": "bitmap", **({"conf": a.conf} if a.conf is not None else {}),
                **({"max_objects": a.max_objects} if a.max_objects else {}), **({"keywords": a.keywords} if a.keywords else {})}
    arm = Path(a.out) / a.arm; folder = arm / (split_name(a.split) if a.shift else a.split); folder.mkdir(parents=True, exist_ok=True)
    info = {"model": "Cactus-Compute Mirage", "weights": str(Path(a.weights).resolve()), "size_bytes": os.path.getsize(a.weights), "file_bytes": os.path.getsize(a.weights), "parameters": parameters(a.weights),
            "weights_sha256": fetch._sha256(a.weights),
            "runtime": f"native cactus engine {fetch.ENGINE_VERSION} (CPU), cactus-compute {cactus.__version__}", "threads": a.threads,
            "settings": settings, "defaults_used": "conf 0.3 when absent, all sections, language en",
            "mask_rule": {"rule": a.rule, "name_regex": SOLAR_NAME.pattern if a.rule == "names" else None, "min_score": a.min_score,
                          "definition": "union of bitmap masks of selected objects after dropping repeated boxes; higher score wins instance overlaps"},
            "predictor": {"factory": "solar.mirage.bench:factory", "kwargs": {"weights": str(Path(a.weights).resolve()), "settings": settings,
                                                                             "rule": a.rule, "min_score": a.min_score}},
            "selection": a.note, "latency": "wall time of describe() on a shared, busy machine: provisional"}
    if (arm / "arm.json").exists():
        old = json.load(open(arm / "arm.json"))
        for key in ("weights_sha256", "settings", "mask_rule"):
            if old[key] != info[key]:
                raise SystemExit(f"{arm}/arm.json has a different {key}; use another --arm")
    else:
        json.dump(info, open(arm / "arm.json", "w"), indent=1)
    rows = shift_rows(a.split, ROOT, a.limit) if a.shift else eval_rows(a.split, a.limit)
    if a.subset:
        rows = val_subsets()[a.subset == "tune"]
        if a.shift: rows = rows[rows.source != "bradbury"]
        if a.split != "val" or a.limit: raise SystemExit("--subset is for val, without --limit")
    i, n = map(int, a.shard.split("/")); rows = rows.iloc[i::n]
    meta_path = folder / "meta.jsonl"
    done = set()
    if meta_path.exists():
        for line in open(meta_path):
            try: done.add(json.loads(line)["sample_id"])
            except ValueError: pass
    todo = [r for r in rows.itertuples() if r.sample_id not in done]
    print(f"{len(rows)} rows, {len(todo)} to do", flush=True)
    vision = cactus.Mirage(weights=a.weights)
    vision.describe(np.zeros((512, 512, 3), np.uint8), **settings)
    began = time.time()
    with open(meta_path, "a") as meta:
        for c, row in enumerate(todo, 1):
            rgb = np.ascontiguousarray(shifted(image(row))) if a.shift else image(row)
            t = time.perf_counter(); result = vision.describe(rgb, **settings); ms = (time.perf_counter() - t) * 1e3
            semantic, instance, records = to_maps(select(result, a.rule, a.min_score), *rgb.shape[:2])
            Image.fromarray(semantic.astype(np.uint8) * 255).save(folder / f"{row.sample_id}.png")
            if records: Image.fromarray(instance).save(folder / f"{row.sample_id}.inst.png")
            if a.raw:
                with open(folder / "raw.jsonl", "a") as f: f.write(json.dumps({"sample_id": row.sample_id, "result": result}) + "\n")
            meta.write(json.dumps({"sample_id": row.sample_id, "latency_ms": round(ms, 1), "instances": records, "extra": slim(result)}, ensure_ascii=False) + "\n"); meta.flush()
            if c % 100 == 0: print(f"{c}/{len(todo)} {(time.time() - began) / c:.2f} s/row", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
