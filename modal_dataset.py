"""Build the train+val pack in a Modal CPU container, straight from the public sources.

    modal run --detach modal_dataset.py              # download, build, pack, check, store on the volume
    modal run --detach modal_dataset.py --expect ""  # no check, after a deliberate change of the dataset

An alternative to building locally and uploading 16 GB with scripts/upload_pack.py. BDAPPV (8 GB) comes from
Hugging Face, Bradbury (45 GB of GeoTIFFs and the annotation tables) from figshare; every figshare file is
checked against its published MD5. The download, build and pack scripts are the ones for a local build.
The result is accepted if its content hash is CONTENT_SHA256: every decoded image and mask, every label and the
manifest are then those used for the published results. The hash of the tar itself is not compared, because the
WebP encoder writes slightly different bytes for the same pixels on different machines (solar/data/content.py).
Only train and val are stored: the test images and masks exist in the container during the build and are discarded with it.
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
CODE, VOL = "/root/code", "/vol"
NAME = "solar512_trainval"
CONTENT_SHA256 = "0ded9a707deb93b366bc6b1f4f547eba55aa05d178971cebcbe536555c59ce67"
CORES, MEM_GIB, TIMEOUT = 16, 32, 60 * 60
USD_PER_S = CORES * 0.0000131 + MEM_GIB * 0.00000222  # modal.com/pricing read 2026-12-25

app = modal.App("solar-dataset")
vol = modal.Volume.from_name("solar-baselines", create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy==2.4.6", "pandas==3.1.2", "pillow==13.0.0", "pyarrow==27.0.0", "scipy==1.17.1", "scikit-image==0.26.0",
                 "opencv-python-headless==5.1.0.95", "tifffile==2026.3.3", "imagecodecs==2026.3.6", "huggingface_hub")
    # The bicubic resize is a float32 matrix product; BLAS kernel and thread count decide how a few rounding ties go. One thread
    # and AVX2 kernels reproduce the original dataset. An unpinned build differed by 1 grey level in 8,877 values.
    .env({"PYTHONPATH": CODE, "OPENBLAS_CORETYPE": "Haswell", "OPENBLAS_NUM_THREADS": "1", "SOLAR_WORK": "/root/work"})
)
if modal.is_local():
    image = image.add_local_dir(HERE / "solar", f"{CODE}/solar", ignore=["**/__pycache__", "mirage/**", "mirage_modal/**"])
    for script in ("download_data.py", "build_solar512.py", "pack_dataset.py"):
        image = image.add_local_file(HERE / "scripts" / script, f"{CODE}/scripts/{script}")


@app.function(image=image, volumes={VOL: vol}, cpu=CORES, memory=MEM_GIB * 1024, timeout=TIMEOUT, retries=0, max_containers=1)
def build(expect: str) -> dict:
    start, times = time.time(), {}

    def lap(name: str) -> None:
        times[name] = round(time.time() - start - sum(times.values()))
        print(f"{name}: {times[name]} s", flush=True)

    def script(name: str, *args: str) -> None:
        subprocess.run([sys.executable, f"{CODE}/scripts/{name}", *args], check=True)

    script("download_data.py", "--workers", "16")
    lap("download_s")
    script("build_solar512.py", "--out", "/root/solar512", "--workers", str(CORES), "--tiff-workers", str(CORES), "--skip-qa")
    lap("build_s")
    tar = Path("/root/pack") / f"{NAME}.tar"
    script("pack_dataset.py", "--dataset", "/root/solar512", "--splits", "train", "val", "--out", str(tar), "--workers", str(CORES))
    lap("pack_s")
    info = json.loads(tar.with_suffix(".json").read_text())
    print("PACK " + json.dumps(info), flush=True)
    # Kept even if the hash is wrong, under another name, so that the difference can be examined.
    from solar.data import content

    info["content_sha256"] = content.content_sha256(content.tar_contents(tar, CORES))
    tar.with_suffix(".json").write_text(json.dumps(info, indent=1))
    lap("check_s")
    good = not expect or info["content_sha256"] == expect
    target = Path(VOL) / (NAME if good else f"{NAME}_mismatch")
    for suffix in (".tar", ".json"):
        subprocess.run(["cp", str(tar.with_suffix(suffix)), f"{target}{suffix}"], check=True)
    vol.commit()
    lap("store_s")
    result = {"matches_expected": good if expect else None, **times, "seconds": round(time.time() - start),
              "est_cost_usd": round((time.time() - start) * USD_PER_S, 3), "content_sha256": info["content_sha256"], "tar_sha256": info["tar_sha256"]}
    print("RESULT " + json.dumps(result), flush=True)
    return result


@app.local_entrypoint()
def main(expect: str = CONTENT_SHA256):
    print(f"{USD_PER_S * 3600:.2f} USD/h, at most {USD_PER_S * TIMEOUT:.2f} USD")
    print(build.remote(expect))
