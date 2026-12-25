"""Predict with the fine-tuned perception model in its training form (JAX), without the engine and without the text decoder.

  python scripts/mirage_predict_jax.py --run "$SOLAR_WORK/mirage/runs/<run>" --arm mirage_ft_jax --split val --min-score 0.3 [--shift]

Every head proposal at or above the score is a panel; its mask is the mask head's. The 60 attention matrices go through the 2-bit quantiser,
exactly as in training, everything else is float32. Same prediction layout as the other arms, so mirage_cutoff.py and evaluate.py work on it.
Writes <arm>/perception.safetensors: the values the model needs, in one file (float32 before the 2-bit quantiser)."""
import argparse, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax, jax.numpy as jnp, numpy as np
from cactus.model.quantize import cq_ste
from flax.traverse_util import flatten_dict, unflatten_dict
from safetensors.numpy import load_file, save_file
from solar.eval import contract
from solar.eval.select import WORK
from solar.eval.shift import shift_rows, shifted, split_name
from solar.mirage.data import PUBLISHED_CKPT, ROOT, eval_rows, image
from solar.mirage.model import dense, encode, full_masks, load, proposals
from solar.mirage.runs import quantised
PERCEPTION = ("dense/", "registers", "pe_gate", "stem/", "body_", "top_", "enc_norm/", "level_")


def perception(folder):
    """{name: float32 array} of the encoder and dense head: the run's values over the published ones."""
    params, cfg = load(PUBLISHED_CKPT); flat = {"/".join(k): np.asarray(v, np.float32) for k, v in flatten_dict(params).items()}
    trained = load_file(str(Path(folder) / "params.safetensors")); assert set(trained) <= set(flat)
    return {n: np.asarray(trained.get(n, v), np.float32) for n, v in flat.items() if n.startswith(PERCEPTION)}, cfg


@partial(jax.jit, static_argnums=0)
def predict(cfg, params, pixels, cut):
    out = dense(cfg, params["dense"], encode(cfg, params, pixels)); boxes, scores = proposals(cfg, out)
    def one(a):
        o, b, s = a
        m = full_masks({k: v[None] for k, v in o.items()}, b[None])[0] & (s >= cut)[:, None, None]
        return jnp.where(m.any(0), m.argmax(0) + 1, 0).astype(jnp.uint8)  # proposals are sorted by score: the higher one wins
    return boxes, scores, jax.lax.map(one, ({k: out[k] for k in ("coef", "protos")}, boxes, scores))


def main():
    p = argparse.ArgumentParser(); p.add_argument("--run", required=True); p.add_argument("--arm", required=True)
    p.add_argument("--split", required=True, choices=["val", "test", "test_full"]); p.add_argument("--shift", action="store_true")
    p.add_argument("--min-score", type=float, default=.3); p.add_argument("--batch", type=int, default=8); p.add_argument("--root", type=Path, default=WORK); p.add_argument("--note", default="")
    p.add_argument("--limit", type=int, help="fixed stratified subset of this size, the one evaluate.py --limit scores (quick try-out)")
    a = p.parse_args(); folder = a.root / "preds" / a.arm; folder.mkdir(parents=True, exist_ok=True)
    flat, cfg = perception(a.run); path = folder / "perception.safetensors"
    if not path.exists(): save_file(flat, str(path))
    sha, rule = contract.file_sha256(path), {"rule": "all", "min_score": a.min_score, "definition": "union of the masks of all head proposals at or above min_score; higher score wins instance overlaps"}
    old = contract.read_arm(a.arm, a.root) if (folder / "arm.json").exists() else {}
    if old and (old["weights_sha256"], old["mask_rule"]) != (sha, rule): sys.exit(f"{folder}/arm.json has other weights or another score; use another --arm")
    contract.update_arm(a.arm, a.root, model="Cactus-Compute Mirage, encoder and dense head only", weights=str(path), file_bytes=path.stat().st_size, parameters=int(sum(v.size for v in flat.values())),
                        weights_sha256=sha, runtime=f"JAX {jax.__version__} on {jax.devices()[0].device_kind}, float32, 60 attention matrices through the 2-bit quantiser", mask_rule=rule, selection=a.note or old.get("selection", ""))
    params = jax.device_put(unflatten_dict({tuple(n.split("/")): jnp.swapaxes(cq_ste(jnp.swapaxes(jnp.asarray(v), -1, -2), 2), -1, -2) if quantised(n) else jnp.asarray(v) for n, v in flat.items()}))
    rows = list((shift_rows(a.split, ROOT, a.limit) if a.shift else eval_rows(a.split, a.limit)).itertuples())
    writer = contract.Writer(a.arm, split_name(a.split) if a.shift else a.split, a.root); began = time.time()
    get = lambda r: np.ascontiguousarray(shifted(image(r))) if a.shift else image(r)
    with ThreadPoolExecutor(4) as pool:
        parts = [rows[i:i + a.batch] for i in range(0, len(rows), a.batch)]; ahead = [[pool.submit(get, r) for r in x] for x in parts[:4]]
        for n, part in enumerate(parts):
            pixels = np.stack([f.result() for f in ahead.pop(0)]); t = time.time()
            if n + 4 < len(parts): ahead.append([pool.submit(get, r) for r in parts[n + 4]])
            pixels = np.concatenate([pixels, np.repeat(pixels[-1:], a.batch - len(part), 0)])
            boxes, scores, maps = jax.device_get(predict(cfg, params, pixels, a.min_score)); ms = (time.time() - t) * 1e3 / len(part)
            for r, b, s, m in zip(part, boxes, scores, maps):
                seen, items = set(), []
                for k, (x, y) in enumerate(zip(b, s), 1):
                    if y >= a.min_score and tuple(x) not in seen:
                        seen.add(tuple(x)); items.append({"k": k, "score": float(y), "bbox": [round(float(v) * .512, 2) for v in x]})
                writer.write(r.sample_id, m > 0, ms, m, items, {"latency": "GPU batch time per tile, not a benchmark timing"})
            if n % 100 == 0: print(f"{n * a.batch}/{len(rows)} {time.time() - began:.0f} s", flush=True)
    writer.close(); print("done", len(rows), flush=True)


if __name__ == "__main__":
    main()
