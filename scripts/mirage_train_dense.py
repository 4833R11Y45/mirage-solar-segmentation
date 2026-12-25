"""Specialise Mirage's perception on solar panels, starting from the published checkpoint.

  python scripts/mirage_train_dense.py --name head_pilot --scope head --rows 6000 --steps 4000

scope head: the dense head (detector + mask head, 274k floats). scope encoder: also stem, all encoder blocks, norms and
gates; the 2-bit attention projections are trained through the repo's straight-through quantiser.
Writes <work>/runs/<name>/{log.jsonl,params.safetensors,mirage.cact,config.json}. Only train rows are used for gradients.
"""
import argparse, hashlib, json, os, sys, time
import multiprocessing
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax, jax.numpy as jnp, numpy as np, optax
from cactus.model.mirage import load_mirage
from cactus.model.quantize import cq_ste
from flax.traverse_util import flatten_dict, unflatten_dict
from solar.mirage import cact
from solar.mirage import keep
from solar.mirage.augment import sample
from solar.mirage.data import PUBLISHED_CACT, PUBLISHED_CKPT, WORK, balanced, eval_rows, val_subsets
from solar.mirage.evaluate import THRESHOLDS, _iou, _sources, pick_threshold, run, summary
from solar.mirage.losses import WEIGHTS, losses
from solar.mirage.model import dense, encode, load
from solar.mirage.runs import quantised

ENCODER = ("stem/", "body_", "top_", "enc_norm/", "level_")




def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True); p.add_argument("--scope", choices=["head", "encoder"], default="head")
    p.add_argument("--rows", type=int, default=6000, help="balanced over sources; 0 = every usable train row"); p.add_argument("--steps", type=int, default=4000); p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3); p.add_argument("--encoder-lr", type=float, default=1e-4)
    p.add_argument("--small-power", type=float, default=0.0); p.add_argument("--seed", type=int, default=0); p.add_argument("--workers", type=int, default=4)
    p.add_argument("--jitter", type=float, default=0.0, help="chance of a random zoom and shift (against the centred BDAPPV panels)")
    p.add_argument("--encoder-delay", type=int, default=0, help="steps before the encoder starts to move")
    p.add_argument("--minutes", type=float, default=0, help="stop training after this long, then export and score as usual")
    p.add_argument("--log-every", type=int, default=100); p.add_argument("--stop-after", type=int, default=0, help="leave after this many steps, with no export (to compare machines step by step)")
    p.add_argument("--accumulate", type=int, default=1, help="micro-batches per step (same effective batch, less memory)")
    p.add_argument("--init", help="run directory to continue from (our own runs only)"); p.add_argument("--eval-every", type=int, default=2000, help="save the weights and score the tune tiles this often, so a killed run keeps its last weights; 0 = only at the end")
    p.add_argument("--ids-file", type=Path, help="train on these sample ids only, one per line (few-label runs); overrides --rows")
    p.add_argument("--keep-images", type=Path, help="folder of ordinary photos: also match the published model's own outputs on them, so that it keeps its other abilities")
    p.add_argument("--keep-batch", type=int, default=16); p.add_argument("--keep-weight", type=float, default=1.0)
    p.add_argument("--resume", action="store_true", help="continue from state.safetensors in the run folder, if there is one, exactly where it was saved")
    a = p.parse_args()
    out = WORK / "runs" / a.name; out.mkdir(parents=True, exist_ok=True)
    params, cfg = load(PUBLISHED_CKPT)
    raw = {"/".join(k): v for k, v in flatten_dict(load_mirage(str(PUBLISHED_CKPT))[0]).items()}
    flat = {"/".join(k): v for k, v in flatten_dict(params).items()}
    teacher = {k: v for k, v in flat.items() if k.startswith(("dense/", "registers", "pe_gate") + ENCODER)}
    photos = sorted(a.keep_images.glob("*.jpg")) if a.keep_images else []
    if a.keep_images and len(photos) < a.keep_batch: raise SystemExit(f"no photos in {a.keep_images}")
    names = [n for n in flat if n.startswith("dense/") or (a.scope == "encoder" and n.startswith(ENCODER) and n != "top_11/attn_gate")]
    train = {n: jnp.asarray(raw[n], jnp.float32) if quantised(n) else flat[n] for n in names}
    start = "published mirage.safetensors"
    if a.init:
        from safetensors.numpy import load_file
        prev = load_file(str(Path(a.init) / "params.safetensors")); start += f" -> {a.init}"
        train = {n: jnp.asarray(prev.get(n, v)) for n, v in train.items()}
        flat.update({n: jnp.asarray(v) for n, v in prev.items() if n not in train and not quantised(n)})
        assert all(n in train or not quantised(n) for n in prev)
    base = {k: v for k, v in flat.items() if k not in train and k.startswith(("dense/", "registers", "pe_gate") + ENCODER)}
    rows = balanced(eval_rows("train"), a.rows // 3, a.seed) if a.rows else eval_rows("train"); assert set(rows.split) == {"train"}
    if a.ids_file:
        wanted = a.ids_file.read_text().split(); rows = eval_rows("train"); rows = rows[rows.sample_id.isin(wanted)]
        if len(rows) != len(set(wanted)): raise SystemExit(f"{len(set(wanted)) - len(rows)} ids are not usable train rows")
        print(f"training on {len(rows)} tiles: {rows.source.value_counts().to_dict()}, with panels {int(rows.has_panel.sum())}", flush=True)
    # What must be equal for a resumed run to be the same run.
    same = json.dumps({**{k: v for k, v in vars(a).items() if k not in ("resume", "workers", "minutes", "log_every", "stop_after", "eval_every", "ids_file", "keep_images")}, "photos": len(photos), "tiles": hashlib.sha256("".join(rows.sample_id).encode()).hexdigest()}, sort_keys=True)
    json.dump({**{k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, "start": start, "weights": WEIGHTS, "trained_values": int(sum(v.size for v in train.values())), "leaves": len(train)}, open(out / "config.json", "w"), indent=1)

    def assemble(t, base=base):
        t = {n: jnp.swapaxes(cq_ste(jnp.swapaxes(v, -1, -2), 2), -1, -2) if quantised(n) else v for n, v in t.items()}
        return unflatten_dict({tuple(n.split("/")): v for n, v in {**base, **t}.items() if n != "teacher"})

    def loss_fn(t, base, batch):
        q = assemble(t, base); (rgb, boxes, used, picked, masks), other = batch[:5], batch[5:]
        features = encode(cfg, q, rgb)
        if a.scope == "head": features = jax.lax.stop_gradient(features)
        total, parts = losses(dense(cfg, q["dense"], features), boxes, used, picked, masks, WEIGHTS, a.small_power)
        if other:
            k, more = keep.loss(cfg, q, base["teacher"], other[0]); total, parts = total + a.keep_weight * k, {**parts, **more}
        return total, parts

    warm = lambda lr: optax.warmup_cosine_decay_schedule(0, lr, 200, a.steps, lr * .02)
    decay = lambda t: jax.tree.map(lambda v: v.ndim > 1, t)
    # Clip each group on its own: encoder gradients are ~100x larger and would otherwise use up the head's budget.
    late = lambda lr: optax.join_schedules([optax.constant_schedule(0.0), optax.warmup_cosine_decay_schedule(0, lr, 200, a.steps - a.encoder_delay, lr * .02)], [a.encoder_delay])
    group = lambda schedule: optax.chain(optax.clip_by_global_norm(5.0), optax.adamw(schedule, weight_decay=1e-4, mask=decay))
    opt = optax.multi_transform({"head": group(warm(a.lr)), "encoder": group(late(a.encoder_lr))},
                                lambda t: {n: "head" if n.startswith("dense/") else "encoder" for n in t})
    state, ema = opt.init(train), train

    @jax.jit
    def step(t, s, e, i, base, batch):
        grad = jax.value_and_grad(loss_fn, has_aux=True)
        if a.accumulate == 1: (l, parts), g = grad(t, base, batch)
        else:
            micro = jax.tree.map(lambda x: x.reshape(a.accumulate, -1, *x.shape[1:]), batch)
            add = lambda total, b: (jax.tree.map(jnp.add, total, grad(t, base, b)), None)
            zero = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), jax.eval_shape(grad, t, base, jax.tree.map(lambda x: x[0], micro)))
            (l, parts), g = jax.tree.map(lambda x: x / a.accumulate, jax.lax.scan(add, zero, micro)[0])
        norm = optax.global_norm(g); u, s = opt.update(g, s, t); t = optax.apply_updates(t, u)
        d = jnp.minimum(.999, (1 + i) / (10 + i))
        return t, s, jax.tree.map(lambda x, y: d * x + (1 - d) * y, e, t), l, parts, norm

    def save(e, tag=""):
        from safetensors.numpy import save_file
        part = out / f"params{tag}.part"; save_file({n: np.asarray(v) for n, v in e.items()}, str(part)); os.replace(part, out / f"params{tag}.safetensors")

    def save_state(step):
        """Everything the next step needs, in one file: weights, their average, optimiser state and the number of finished steps."""
        from safetensors.numpy import save_file
        leaves = jax.tree.leaves((train, state, ema)); part = out / "state.part"
        save_file({f"{n:05d}": np.asarray(v) for n, v in enumerate(leaves)}, str(part), metadata={"step": str(step), "same": same}); os.replace(part, out / "state.safetensors")
        (out / "saved_step.txt").write_text(str(step))

    start = 0
    if a.resume and (out / "state.safetensors").exists():
        from safetensors import safe_open
        with safe_open(str(out / "state.safetensors"), "np") as f:
            if f.metadata()["same"] != same: raise SystemExit(f"cannot resume, other settings or tiles:\n{f.metadata()['same']}\n{same}")
            start = int(f.metadata()["step"]); leaves, tree = jax.tree.flatten((train, state, ema))
            train, state, ema = jax.tree.unflatten(tree, [jnp.asarray(f.get_tensor(f"{n:05d}"), v.dtype) for n, v in enumerate(leaves)])
        print(f"resumed after {start} steps", flush=True)

    report, tune = val_subsets(); log = open(out / "log.jsonl", "a"); everything = [SimpleNamespace(split=r.split, sample_id=r.sample_id) for r in rows.itertuples()]
    order = np.random.default_rng(a.seed); queue = []
    pool = ThreadPoolExecutor(a.workers) if a.workers <= 4 else ProcessPoolExecutor(a.workers, multiprocessing.get_context("spawn"))
    def batches(skip):  # the order depends on the seed only, so a resumed run gets the batches it would have had
        k = 0
        while True:
            perm = order.permutation(len(everything))
            for j in range(0, len(perm) - a.batch + 1, a.batch):
                if k < skip: k += 1; continue
                yield [pool.submit(sample, everything[x], a.seed * 10**8 + k * 1000 + m, a.jitter) for m, x in enumerate(perm[j:j + a.batch])]; k += 1
    def photo_batches(skip):
        k = 0
        while True:
            perm = np.random.default_rng([a.seed, 7, k // max(1, len(photos) // a.keep_batch)]).permutation(len(photos))
            for j in range(0, len(perm) - a.keep_batch + 1, a.keep_batch):
                if k >= skip: yield [pool.submit(keep.photo, str(photos[x]), [a.seed, k, m]) for m, x in enumerate(perm[j:j + a.keep_batch])]
                k += 1
    extra = photo_batches(start) if photos else None; extras = [next(extra) for _ in range(12)] if photos else []
    if photos: base = {**base, "teacher": unflatten_dict({tuple(n.split("/")): v for n, v in teacher.items()})}
    source = batches(start); queue = [next(source) for _ in range(12)]
    began, wait = time.time(), 0.0
    launched = time.time()
    i = start - 1
    for i in range(start, a.steps):
        if a.stop_after and i >= a.stop_after: pool.shutdown(cancel_futures=True); return
        if a.minutes and time.time() - launched > a.minutes * 60:
            print(f"time limit: stopped at step {i} of {a.steps}", flush=True); save_state(i); break
        t0 = time.time(); batch = tuple(np.stack(x) for x in zip(*[f.result() for f in queue.pop(0)])); wait += time.time() - t0; queue.append(next(source))
        if photos: batch = (*batch, np.stack([f.result() for f in extras.pop(0)])); extras.append(next(extra))
        train, state, ema, l, parts, norm = step(train, state, ema, i, base, batch)
        if i == start + 20: began, wait = time.time(), 0.0
        if i % a.log_every == 0 or i == a.steps - 1:
            r = {"step": i, "loss": float(l), "norm": float(norm), **{k: round(float(v), 4) for k, v in parts.items()}, "s_per_step": round((time.time() - began) / max(1, i - start - 20), 3), "data_wait": round(wait / max(1, i - start - 20), 3)}
            if not np.isfinite(r["loss"]): raise SystemExit(f"loss is not finite at step {i}")
            log.write(json.dumps(r) + "\n"); log.flush(); print(r, flush=True)
        if a.eval_every and (i + 1) % a.eval_every == 0 and i + 1 < a.steps:
            save(ema); save_state(i + 1); full = jax.tree.map(jnp.asarray, assemble(ema)); rt = run(cfg, full, tune); th = pick_threshold(rt)
            print(f"tune @ {i + 1} t={th}\n{summary(rt, th)}", flush=True)
    save(ema); (out / "saved_step.txt").write_text("end")
    full = assemble(ema); final = unflatten_dict({tuple(n.split("/")): np.asarray(v) for n, v in ema.items()})
    print("tensors written", cact.write(PUBLISHED_CACT, str(out / "mirage.cact"), PUBLISHED_CACT, PUBLISHED_CKPT, final))
    th = pick_threshold(run(cfg, full, tune)); table = summary(run(cfg, full, report), th)
    at = int(np.argmin(np.abs(THRESHOLDS - th))); moved = {n: round(float(_iou(r)[at]), 3) for n, r in _sources(run(cfg, full, report, shift=96))}
    stats = jax.devices()[0].memory_stats() or {}
    text = f"threshold {th} (tune subset)\n{table.to_string()}\npixel_IoU with tiles shifted by 96 px: {moved}\nsteps/s {(i + 1 - start) / (time.time() - began):.2f} peak GPU MB {stats.get('peak_bytes_in_use', 0) >> 20}"
    (out / "val_report_jax.txt").write_text(text); print(text, flush=True)


if __name__ == "__main__":
    main()
