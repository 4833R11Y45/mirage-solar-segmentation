"""Which .cact tensors hold Mirage's perception weights, and can they be written back exactly? No GPU needed.

Prints index, checkpoint name, stored shape, dtype and bits, then writes the published values back into a copy and compares
bytes. Seen with cactus-compute 4.4.1: 2 of 21.6M bytes differ (ties in the 2-bit packer, in two attention matrices), and only
top_11/attn_gate is not located (two stored scalars are equal)."""
import argparse, filecmp, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from cactus.model.mirage import load_mirage
from flax.traverse_util import flatten_dict, unflatten_dict
from solar.mirage import cact
from solar.mirage.data import PUBLISHED_CACT, PUBLISHED_CKPT
p = argparse.ArgumentParser(description=__doc__); p.add_argument("--cact", default=str(PUBLISHED_CACT)); p.add_argument("--checkpoint", default=str(PUBLISHED_CKPT)); a = p.parse_args()
flat = {"/".join(k): np.asarray(v) for k, v in flatten_dict(load_mirage(a.checkpoint)[0]).items()}
names = [n for n in flat if n.startswith(("dense/", "stem/", "body_", "top_", "enc_norm", "level_", "registers", "slot_proj", "pe_gate"))]
found, missing = cact.locate(a.cact, a.checkpoint, names); kind = {1: "FP16", 2: "FP32", 3: "CQ"}
for n, (i, t, r) in sorted(found.items(), key=lambda x: x[1][0]): print(i, n, r["shape"], kind[r["dtype"]], f"{r['bits']}-bit" if r["bits"] else "", "transposed" if t else "")
print("not located:", missing)
with tempfile.TemporaryDirectory() as d:
    cact.write(a.cact, f"{d}/copy.cact", a.cact, a.checkpoint, unflatten_dict({tuple(n.split("/")): flat[n] for n in found}))
    same = filecmp.cmp(a.cact, f"{d}/copy.cact", shallow=False); x, y = (np.fromfile(f, np.uint8) for f in (a.cact, f"{d}/copy.cact"))
    print("round trip byte-identical:", same, "| differing bytes:", int((x != y).sum()), "of", len(x))
