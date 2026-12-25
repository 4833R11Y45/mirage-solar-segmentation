"""describe() on COCO photos in Modal CPU containers, one JSON line per photo. Optional: scripts/mirage_retention.py does the same locally.

    modal run modal_mirage_photos.py --weights mirage.cact --ids-file ids.txt --split val2017 --out base.0.jsonl

Each container downloads its photos by COCO image id. Same engine set-up as modal_mirage.py: AVX2 kernels, Intel, Ubuntu 24.04.
Rerun the same command after a failure: finished photos are skipped."""
import json
import sys
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
if (HERE / "solar").is_dir():
    sys.path.insert(0, str(HERE))
CODE, VOL = "/root/code", "/vol"
app = modal.App("solar-mirage-photos")
volume = modal.Volume.from_name("solar-mirage-eval")
image = (modal.Image.from_registry("ubuntu:24.04", add_python="3.11").apt_install("ca-certificates")
         .pip_install("cactus-compute==4.4.1", "numpy==2.4.6", "pillow==13.0.0").env({"CACTUS_TELEMETRY": "0", "PYTHONPATH": CODE})
         .run_commands("python -c \"from cactus.agent import fetch; print(fetch.fetch_library(dest_dir=fetch.engine_cache_dir()))\""))
for name in ["__init__.py", "mirage/__init__.py", "mirage/decode.py", "mirage_modal/__init__.py", "mirage_modal/store.py", "mirage_modal/worker.py"]:
    image = image.add_local_file(HERE / "solar" / name, f"{CODE}/solar/{name}")


@app.function(image=image, volumes={VOL: volume.read_only()}, cpu=(1.0, 1.0), memory=768, timeout=900, retries=2, max_containers=40, scaledown_window=5, region="eu")
def describe(job):
    import io
    import urllib.request

    import modal.experimental
    import numpy as np
    from PIL import Image
    from solar.mirage_modal import worker
    if not worker.cpu_name().startswith("GenuineIntel"):
        modal.experimental.stop_fetching_inputs()
        return None
    vision, out = worker.model(f"{VOL}/weights/{job['sha']}.cact", job["sha"], 1, {}, "avx2"), []
    for i in job["ids"]:
        raw = urllib.request.urlopen(f"https://s3.amazonaws.com/images.cocodataset.org/{job['split']}/{i:012d}.jpg", timeout=60).read()
        result = vision.describe(np.asarray(Image.open(io.BytesIO(raw)).convert("RGB")))
        for o in result.get("objects") or []:
            o.pop("mask", None)
        out.append({"image_id": i, "result": result})
    return out


@app.local_entrypoint()
def main(weights: str, ids_file: str, split: str, out: str):
    from cactus.agent.fetch import _sha256
    text = Path(ids_file).read_text(); ids = json.loads(text) if text.lstrip().startswith("[") else [int(x) for x in text.split()]
    sha, path = _sha256(weights), Path(out)
    done = {json.loads(line)["image_id"] for line in open(path)} if path.exists() else set()
    if not any(e.path == f"weights/{sha}.cact" for e in volume.listdir("/", recursive=True)):
        with volume.batch_upload() as batch:
            batch.put_file(weights, f"/weights/{sha}.cact")
    todo = [i for i in ids if i not in done]
    for _ in range(12):  # a job sent back by a host with another CPU vendor is tried again
        jobs = [{"sha": sha, "split": split, "ids": todo[s:s + 20]} for s in range(0, len(todo), 20)]
        with open(path, "a") as f:
            for rows in describe.map(jobs, order_outputs=False, return_exceptions=True):
                if isinstance(rows, list):
                    f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)); f.flush(); done |= {r["image_id"] for r in rows}
                elif rows is not None:
                    print("job failed:", type(rows).__name__, str(rows)[:200], flush=True)
        todo = [i for i in ids if i not in done]
        print(len(ids) - len(todo), "of", len(ids), flush=True)
        if not todo:
            return
    raise SystemExit(f"{len(todo)} photos missing; rerun the same command")
