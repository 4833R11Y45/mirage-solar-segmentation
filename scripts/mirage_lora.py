"""Decoder LoRA with the official trainer, on stock or specialised perception weights.

  python scripts/mirage_lora.py --name lora_stock --data <jsonl dir>                      # arm mirage_lora
  python scripts/mirage_lora.py --name lora_head  --data <jsonl dir> --perception <run>   # arm mirage_head_lora

The official trainer computes detection slots from --checkpoint, so with --perception the decoder learns to point at the
NEW head's proposals. Its build step starts from the published archive; the perception tensors are then written on top."""
import argparse, os, sys, time
from pathlib import Path
from types import SimpleNamespace
os.environ["CACTUS_TELEMETRY"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cactus.model.checkpoints import read_checkpoint, write_checkpoint
import numpy as np
from cactus.model import mirage_finetune
from cactus.model.mirage_finetune import finetune_main
from flax.traverse_util import flatten_dict, unflatten_dict
from safetensors.numpy import load_file
from solar.mirage import cact
from solar.mirage.labels import NAME
from solar.mirage.data import PUBLISHED_CACT, PUBLISHED_CKPT, WORK

p = argparse.ArgumentParser()
p.add_argument("--name", required=True); p.add_argument("--data", required=True); p.add_argument("--perception")
p.add_argument("--epochs", type=int, default=3); p.add_argument("--batch", type=int, default=16); p.add_argument("--lr", type=float, default=3e-4)
p.add_argument("--snap", action="store_true", help="name every detection that lies on a panel, not only those matching a label at IoU 0.5")
p.add_argument("--name-all", action="store_true", help="list every detection as one 'solar panel' entity; a score cut-off then does the filtering")
p.add_argument("--rank", type=int, default=16); p.add_argument("--seed", type=int, default=0)
a = p.parse_args(); out = WORK / "lora" / a.name; out.mkdir(parents=True, exist_ok=True); base = PUBLISHED_CKPT
if a.perception:
    trained = load_file(a.perception + "/params.safetensors"); ck = read_checkpoint(str(PUBLISHED_CKPT)); flat = flatten_dict(ck["params"])
    for n, v in trained.items():
        k = tuple(n.split("/")); assert flat[k].shape == v.shape, n; flat[k] = v
    ck["params"] = unflatten_dict(flat); base = out / "base.safetensors"; write_checkpoint(str(base), {k: v for k, v in ck.items() if v is not None})
official, calls = mirage_finetune.prepare, []


def snap(row, look, frozen, cfg):
    """The official matching needs IoU 0.5 one to one, so a rough box on a large installation is taught as "not a panel".
    Here each detection with half its area inside a labelled box (or IoU 0.3 with it) takes that label's id and size."""
    image, answer, language = row
    pixels, extent = mirage_finetune.read_image(image, cfg); boxes, _, count = look(frozen, pixels[None], extent[None])[2][0]
    if a.name_all and "solar panels" in (answer.get("scene") or {}):  # ordinary photos keep their own answers
        every = [{"id": 1, "name": NAME, "bbox": [float(v) for v in box]} for box in mirage_finetune.source_boxes(np.asarray(boxes)[0], int(count[0]), extent, cfg)]
        return image, {**answer, "objects": every}, language
    found, labels, objects, used = mirage_finetune.source_boxes(np.asarray(boxes)[0], int(count[0]), extent, cfg), answer["objects"], [], set()
    for box in found:
        best = None
        for k, label in enumerate(labels):
            g = label["bbox"]; inter = max(0, min(box[2], g[2]) - max(box[0], g[0])) * max(0, min(box[3], g[3]) - max(box[1], g[1]))
            inside = inter / max((box[2] - box[0]) * (box[3] - box[1]), 1e-6); overlap = mirage_finetune.iou(box, g)
            if (inside >= .5 or overlap >= .3) and (best is None or overlap > best[0]): best = (overlap, k)
        if best: used.add(best[1]); objects.append({**labels[best[1]], "bbox": [float(v) for v in box]})
    objects += [label for k, label in enumerate(labels) if k not in used]
    return image, {**answer, "objects": objects}, language


def prepare_on_disk(rows, *rest):
    """The official prepare(), one row at a time, with the encoded images in a disk file (they fill the RAM otherwise)."""
    items, counts, store = [], np.zeros(3, np.int64), None
    file = out / f"memory_{len(calls)}.bin"; calls.append(file)
    for i, row in enumerate(rows):
        (item,), c = official([snap(row, *rest[:3]) if a.snap or a.name_all else row], *rest); counts += c
        if store is None: store = np.memmap(file, item["mem"].dtype, "w+", shape=(len(rows), *item["mem"].shape))
        store[i] = item["mem"]; item["mem"] = store[i]; items.append(item)
    print(f"  prepared  {len(rows)} rows in {time.time() - t:.0f} s since start, {store.nbytes / 1e9:.1f} GB {store.dtype}", flush=True)
    return items, counts


mirage_finetune.prepare = prepare_on_disk
t = time.time(); d = Path(a.data)
finetune_main(SimpleNamespace(train=str(d / "train.jsonl"), validation=str(d / "validation.jsonl"), test=str(d / "test.jsonl"), checkpoint=str(base),
              epochs=a.epochs, batch_size=a.batch, lr=a.lr, lora_rank=a.rank, lora_alpha=2.0 * a.rank, seed=a.seed, checkpoint_dir=str(out), out=str(out / "adapter.safetensors")))
source = out / "adapter.cact"
if a.perception:
    params = unflatten_dict({tuple(n.split("/")): v for n, v in trained.items()})
    print("perception tensors written", cact.write(source, str(out / "mirage.cact"), PUBLISHED_CACT, PUBLISHED_CKPT, params))
else:
    source.replace(out / "mirage.cact")
for file in calls: file.unlink()
print(f"total {time.time() - t:.0f} s  {out / 'mirage.cact'}")
