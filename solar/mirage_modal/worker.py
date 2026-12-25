"""Runs inside the container: one job = some rows of one split. Same steps as scripts/mirage_predict.py per row."""
import hashlib
import io
import json
import os
import time
from pathlib import Path

import numpy as np
from PIL import Image

from solar.mirage.decode import select, slim, to_maps
from solar.mirage_modal.store import pixel_hash

BOOT = time.time()
_model = {}


def cpu_name():
    """Vendor, family and model: the model name is hidden in Modal containers."""
    info = {}
    for line in open("/proc/cpuinfo"):
        key, _, value = line.partition(":")
        info.setdefault(key.strip(), value.strip())
    names = " ".join(info.get("flags", "").split())
    best = next((f for f in ("amx_int8", "avx512_bf16", "avx512_vnni", "avx512f", "avx2") if f in names), "")
    return " ".join([info.get("vendor_id", ""), info.get("cpu family", ""), info.get("model", ""), best])


# Where engine 4.2.2 (x86-64 Linux) keeps the CPU features it found when it was loaded, relative to cactus_load:
# AVX2, AVX-512F, AVX-512 VNNI+VBMI, AVX-512 BF16, AMX. Valid for this one build only, hence the hash.
ENGINE_SHA256 = "239f2e5d2b7b58c82a6b2a6b2d226847db05b526394b5abe2fa732f798f7f1c9"
FEATURES = 0x211601 - 0x68B70


def kernels(limit):
    """Kernel sets the engine will use. limit="avx2" switches the others off, before any weights are loaded.

    The engine picks its kernels from the CPU. AVX-512/AMX kernels round differently from AVX2 ones; scores move by about
    0.001, and the text decoder can then name an object differently, which changes the mask. Modal hosts have AVX-512,
    most laptops and desktops do not, so without this the predictions depend on the machine. The engine has no option for it.
    """
    import ctypes
    from cactus.agent import runtime
    lib = runtime._lib()
    if hashlib.sha256(Path(lib._name).read_bytes()).hexdigest() != ENGINE_SHA256:
        if limit == "native":
            return None
        raise RuntimeError("another engine build: the kernel flags must be located again, or use --kernels native")
    flags = (ctypes.c_uint8 * 5).from_address(ctypes.cast(lib.cactus_load, ctypes.c_void_p).value + FEATURES)
    found = list(flags)
    if any(f > 1 for f in found) or not found[0]:
        raise RuntimeError(f"unexpected CPU feature flags {found}")
    if limit == "avx2":
        flags[1:5] = [0] * 4
    return {"found": found, "used": list(flags)}


def model(weights, sha256, threads, settings, limit):
    """The engine keeps one archive loaded; a warm container reuses it when the job wants the same one."""
    key = (sha256, threads, limit)
    if key not in _model:
        import cactus
        from cactus.agent import runtime
        data = Path(weights).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise RuntimeError(f"{weights} does not have the expected SHA-256")
        _model.clear()
        runtime.set_threads(threads)  # must precede the model
        print("kernels (avx2, avx512f, vnni+vbmi, bf16, amx):", kernels(limit), flush=True)
        vision = cactus.Mirage(weights=weights)
        vision.describe(np.zeros((512, 512, 3), np.uint8), **settings)
        _model[key] = vision
    return _model[key]


def png(array):
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, "PNG")
    return buffer.getvalue()


def place():
    return {"container": os.environ.get("MODAL_TASK_ID", ""), "boot": BOOT, "cpu": cpu_name(),
            "glibc": os.confstr("CS_GNU_LIBC_VERSION")}


def run(job, volume_dir):
    began, cpu = time.time(), time.process_time()
    if job["vendor"] != "any" and not cpu_name().startswith(job["vendor"]):
        return {**place(), "rejected": True, "began": began, "ended": time.time()}
    settings = job["settings"]
    vision = model(f"{volume_dir}/{job['weights']}", job["weights_sha256"], job["threads"], settings, job["kernels"])
    ready, out = time.time(), []
    for n, (sample_id, entry) in enumerate(job["rows"]):
        if job.get("fault") and n >= len(job["rows"]) // 2:
            raise RuntimeError("injected fault")
        with open(f"{volume_dir}/{entry['tar']}", "rb") as f:
            f.seek(entry["offset"])
            rgb = np.asarray(Image.open(io.BytesIO(f.read(entry["size"]))).convert("RGB"))
        if pixel_hash(rgb) != entry["pixels"]:
            raise RuntimeError(f"{sample_id}: decoded pixels differ from the local image")
        t = time.perf_counter()
        result = vision.describe(rgb, **settings)
        ms = (time.perf_counter() - t) * 1e3
        semantic, instance, records = to_maps(select(result, job["rule"], job["min_score"]), *rgb.shape[:2])
        meta = {"sample_id": sample_id, "latency_ms": round(ms, 1), "instances": records, "extra": {**slim(result), "where": "modal_cpu", "host": cpu_name()}}
        out.append((sample_id, png(semantic.astype(np.uint8) * 255), png(instance) if records else None,
                    json.dumps(meta, ensure_ascii=False)))
    ended = time.time()
    return {**place(), "rows": out, "began": began, "ended": ended, "load_s": ready - began, "cpu_s": time.process_time() - cpu}
