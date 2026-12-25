"""Write train/validation/test JSONL for the Mirage decoder LoRA (panel-only answers).

The official trainer's `test` file only feeds its end-of-run score, so it is filled from *val* (tune rows), never
from the benchmark's test split."""
import argparse, collections, json, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.eval.select import image_path
from solar.mirage import labels
from solar.mirage.data import ROOT, SOURCES, WORK, balanced, eval_rows, instances, val_subsets

ap = argparse.ArgumentParser()
ap.add_argument("--train-per-source", type=int, default=1056)
ap.add_argument("--ids-file", type=Path, help="train on these sample ids only, one per line; overrides --train-per-source")
ap.add_argument("--photo-answers", type=Path, help="JSON lines {image_id, result}: the published model's describe() on ordinary photos, added to the training rows so that the decoder keeps its other answers")
ap.add_argument("--photos", type=Path, help="folder with those photos, named by COCO id")
ap.add_argument("--validation", type=int, default=64)
ap.add_argument("--test", type=int, default=10)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()
if not a.ids_file and (a.train_per_source * 3) % 16 or a.validation % 16:
    print("note: sizes that are not multiples of the batch (16) make the trainer compile again for the partial batch")
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
inst = instances()


def usable(rows):
    """A positive whose only region is under 4 px has no instance row: neither a panel answer nor a true negative."""
    return rows[~rows.has_panel | rows.sample_id.isin(inst)]


_, tune = val_subsets()
tune = usable(tune).sample(frac=1, random_state=a.seed)
if len(tune) < a.validation + a.test:  # a dataset built with --sample
    a.validation = max(1, (len(tune) - a.test) // 16) * 16; print(f"only {len(tune)} val tiles: validation {a.validation}, test {a.test}")
    if len(tune) < a.validation + a.test: raise SystemExit("too few val tiles")
splits = {"train": balanced(usable(eval_rows("train")), a.train_per_source, a.seed).sample(frac=1, random_state=a.seed),
          "validation": tune[:a.validation], "test": tune[a.validation:a.validation + a.test]}
if a.ids_file:
    rows = usable(eval_rows("train")); splits["train"] = rows[rows.sample_id.isin(a.ids_file.read_text().split())].sample(frac=1, random_state=a.seed)
assert set(splits["train"].split) == {"train"} and set(tune.split) == {"val"}
lines = {}
for name, rows in splits.items():
    lines[name] = [json.dumps({"image": str(image_path(ROOT, r.split, r.sample_id)),
                                "answer": labels.answer(r, inst.get(r.sample_id) if r.has_panel else None)}) for r in rows.itertuples()]
if a.photo_answers:
    extra = [json.loads(line) for line in open(a.photo_answers)]
    lines["train"] += [json.dumps({"image": str(a.photos.resolve() / f"{x['image_id']:012d}.jpg"), "answer": x["result"]}, ensure_ascii=False) for x in extra]
    random.Random(a.seed).shuffle(lines["train"]); print("ordinary photos added:", len(extra))
for name, rows in lines.items():
    (out / f"{name}.jsonl").write_text("\n".join(rows) + "\n")

# class balance and majority baselines over all trusted train/val rows (not test)
stats = {}
for split in ("train", "val"):
    rows = usable(eval_rows(split))
    for source in (*SOURCES, "all"):
        r = rows if source == "all" else rows[rows.source == source]
        pos = r[r.has_panel]
        count = collections.Counter(labels.count_label(len(inst[s])) for s in pos.sample_id)
        size = collections.Counter(labels.size_class(x, q.source) for q in pos.itertuples() for x in inst[q.sample_id].area_px)
        big = collections.Counter(labels.image_size_class(inst[q.sample_id], q.source) for q in pos.itertuples())
        top = lambda c: {"majority": c.most_common(1)[0][0], "accuracy": round(c.most_common(1)[0][1] / sum(c.values()), 3),
                         "balance": {k: round(v / sum(c.values()), 3) for k, v in c.most_common()}}
        stats[f"{split}/{source}"] = {"rows": len(r), "present": round(float(r.has_panel.mean()), 3),
                                      "count_on_positives": top(count), "instance_size": top(size), "largest_size": top(big)}
(out / "stats.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "rows": {k: len(v) for k, v in splits.items()}, "stats": stats}, indent=1))
for k, v in stats.items():
    print(k, v["rows"], "present", v["present"], *(f"| {n} {v[n]['majority']} {v[n]['accuracy']}" for n in ("count_on_positives", "instance_size", "largest_size")))
