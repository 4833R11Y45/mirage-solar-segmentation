"""Choose the score cut-off on full val and write the filtered predictions of an arm, without running the engine again.

  python scripts/mirage_cutoff.py sweep <arm folder> [<arm folder> ...]             # val only
  python scripts/mirage_cutoff.py apply <arm folder> <new arm folder> <cut-off> <split> [...]
  python scripts/mirage_cutoff.py record <arm folder> <split> [...]                   # writes the cut-off of arm.json per split for evaluate.py

Predict once with --rule all --min-score 0. In the instance map the higher score wins an overlap, so keeping the pixels of instances
at or above the cut-off gives exactly the union the predictor would have written with --min-score. The cut-off chosen is the one with
the best mean over the three sources of the pooled IoU (each source counts the same).

Quick try-out: predict with --limit N and add --limit N to sweep and record. They then use the same fixed subset of N tiles as
evaluate.py --limit N. A cut-off chosen that way is only good for checking that the steps work."""
import json, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from solar.eval.contract import update_arm
from solar.mirage.data import SOURCES, eval_rows, mask
CUTS = np.round(np.arange(.05, .705, .025), 3)  # below the score used for predicting, all cut-offs give the same result


def read(folder, record):
    """Score of the instance shown at each pixel, 0 where there is none."""
    items = record["instances"]
    if not items: return np.zeros((512, 512), np.float32)
    table = np.zeros(max(i["k"] for i in items) + 1, np.float32)
    for i in items: table[i["k"]] = i["score"]
    return table[np.asarray(Image.open(folder / f"{record['sample_id']}.inst.png"))]


def counts(folder, limit=None):
    records = {r["sample_id"]: r for r in map(json.loads, open(folder / "meta.jsonl"))}; rows = eval_rows("val", limit)
    lost = [s for s in rows.sample_id if s not in records]
    if lost: sys.exit(f"{folder}: {len(lost)} of {len(rows)} val rows have no prediction, e.g. {lost[0]}")
    def one(r):
        s, g = read(folder, records[r.sample_id]), mask(r); valid = np.zeros_like(g); valid[:int(r.valid_h), :int(r.valid_w)] = True; g = g & valid
        return [((s >= t) & g).sum() for t in CUTS], [((s >= t) & (s > 0) & valid).sum() for t in CUTS], g.sum()
    with ThreadPoolExecutor(6) as pool: got = list(pool.map(one, rows.itertuples()))
    i, p, g = np.array([x[0] for x in got], float), np.array([x[1] for x in got], float), np.array([x[2] for x in got], float)
    return rows, i, p + g[:, None] - i


def main():
    limit = None
    if "--limit" in sys.argv: at = sys.argv.index("--limit"); limit = int(sys.argv[at + 1]); del sys.argv[at:at + 2]
    if sys.argv[1] == "sweep":
        for name in sys.argv[2:]:
            rows, i, u = counts(Path(name) / "val", limit); per = np.array([i[(rows.source == s).to_numpy()].sum(0) / np.maximum(u[(rows.source == s).to_numpy()].sum(0), 1) for s in SOURCES])
            best = int(per.mean(0).argmax()); np.savez(Path(name) / "val_counts.npz", inter=i, union=u, cuts=CUTS, sample_id=rows.sample_id.to_numpy(str), source=rows.source.to_numpy(str))
            print(f"{Path(name).name}: cut-off {CUTS[best]} | mean of sources {per.mean(0)[best]:.3f} | pooled {i.sum(0)[best] / u.sum(0)[best]:.3f} | " + " ".join(f"{s} {v:.3f}" for s, v in zip(SOURCES, per[:, best]))
                  + " | mean of sources by cut-off " + " ".join(f"{c}:{v:.3f}" for c, v in zip(CUTS, per.mean(0))), flush=True)
        return
    if sys.argv[1] == "record":
        folder = Path(sys.argv[2]); info = json.load(open(folder / "arm.json")); cut = info["mask_rule"]["min_score"]
        for split in sys.argv[3:]:
            low = [i["score"] for r in map(json.loads, open(folder / split / "meta.jsonl")) for i in r["instances"] if i["score"] < cut]
            if low: sys.exit(f"{split}: {len(low)} instances below the cut-off {cut}")
        update_arm(folder.name, folder.parents[1], thresholds={"score": cut, "score_chosen": "best mean over the three sources of the pooled IoU on " + (f"{limit} val tiles" if limit else "full val")},
                   predictions={s: {"weights_sha256": info["weights_sha256"], "score": cut, "limit": limit} for s in sys.argv[3:]})
        return
    source, target, cut, splits = Path(sys.argv[2]), Path(sys.argv[3]), float(sys.argv[4]), sys.argv[5:]
    for split in splits:
        out = target / split; out.mkdir(parents=True, exist_ok=True); lines = []
        for r in map(json.loads, open(source / split / "meta.jsonl")):
            s = read(source / split, r); keep = [i for i in r["instances"] if i["score"] >= cut]; shown = s >= cut if keep else np.zeros((512, 512), bool)
            Image.fromarray(shown.astype(np.uint8) * 255).save(out / f"{r['sample_id']}.png")
            if keep: Image.fromarray(np.where(shown, np.asarray(Image.open(source / split / f"{r['sample_id']}.inst.png")), 0).astype(np.uint16)).save(out / f"{r['sample_id']}.inst.png")
            lines.append(json.dumps({**r, "instances": keep}, ensure_ascii=False))
        (out / "meta.jsonl").write_text("\n".join(lines) + "\n"); print(split, len(lines))


if __name__ == "__main__":
    main()
