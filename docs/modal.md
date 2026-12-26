# Optional: running the same steps on Modal

Nothing in this project needs [Modal](https://modal.com). These scripts run the local code in rented containers, which is how the benchmark models were
trained. They cost money: set a workspace spending limit first. Every figure in USD uses prices read on 2026-12-25.

| script | what it runs |
|---|---|
| `modal_dataset.py` | `download_data.py`, `build_solar512.py`, `pack_dataset.py` |
| `modal_app.py` | SegFormer-B0 and YOLO26n-seg training (`solar/baselines/`) |
| `modal_mirage_train.py` | `mirage_train_dense.py`, `mirage_make_jsonl.py`, `mirage_lora.py` |
| `modal_predict.py` | ONNX predictions, same output as `predict_onnx.py` |
| `modal_mirage.py` | Mirage predictions, same output as `mirage_predict.py` |
| `modal_mirage_photos.py` | Mirage on COCO photos, same output as `mirage_retention.py predict` |

```bash
pip install modal==1.7.1 && modal token new
```

If a run dies because of a spending limit or a lost machine, give the same command again: it continues from the last checkpoint on the volume.

## Data

Only train and val are packed: a training container never holds test data. The SHA-256 of the tar is checked when a training container unpacks it.

```bash
modal run --detach modal_dataset.py              # A: build it in the cloud from Hugging Face and figshare, no upload
python scripts/pack_dataset.py --splits train val --out "$SOLAR_WORK"/pack/solar512_trainval.tar   # B: from the local dataset...
python scripts/verify_pack.py "$SOLAR_WORK"/pack/solar512_trainval.tar
python scripts/upload_pack.py "$SOLAR_WORK"/pack/solar512_trainval.tar                             # ...uploaded in 512 MB parts
```

The pack has 15.9 GB (lossless WebP images). Packing took 28 min with 4 workers.
Route A took 40 min and was billed 1.05 USD (16 cores); route B needs about two hours on a 2 to 3 MB/s uplink.

**The benchmark models were trained on the pack made by route A.** Compared with a pack made from the local dataset, decoded:

| | |
|---|---|
| file names, manifest, masks, YOLO labels | identical |
| images with any different value | 7,577 of 47,401, all BDAPPV |
| largest difference | 1 grey level |
| values affected | 8,877 in total (1.5 per million in these images, 0.24 per million in the pack), at most 7 in one image |
| content hash, cloud pack | `bf66c260a20532af9b6c73b2a1c9f1cab2226dcd911c3efb82cb51d9433d7108` |
| content hash, local pack | `0ded9a707deb93b366bc6b1f4f547eba55aa05d178971cebcbe536555c59ce67` |

The cause is the 400 to 512 px resize, a float32 matrix product: a few values land on a rounding tie, and the BLAS kernel and thread count
decide which way it goes. With one BLAS thread and AVX2 kernels, a different cloud CPU reproduced the local pixels of all 886 images tried (586 of
them among the differing ones); with several threads it did not. The first cloud build ran before the kernels were pinned; the CPU it got was not
recorded, so AVX-512 kernels there are an inference. `modal_dataset.py` now pins both and expects the content hash of the local pack; a complete
build with the pin has not been run. Differences of this size do not matter for training. Test images and all scores
come from one local dataset. The hashes cover decoded pixels, so they do not depend on the image encoder (`solar/data/content.py`).

- Uploading the 15.9 GB pack as one file: Modal's upload credentials expire after about 25 min and a failed large file restarts from zero.
  `upload_pack.py` sends 512 MB parts one by one and continues where it stopped.

## Training SegFormer-B0 and YOLO26n-seg

```bash
modal run modal_app.py::probe --gpu A10,L40S     # throughput and price per epoch, both models
modal run --detach modal_app.py::launch --model segformer --name segformer_b0_jit --gpu L40S --epochs 40 --jitter 0.7 --minutes 115
modal run --detach modal_app.py::launch --model yolo --name yolo26n_seg_jit --gpu L40S --epochs 100 --jitter 0.7 --minutes 155
modal volume get solar-baselines runs/segformer_b0_jit "$SOLAR_WORK/runs/"
```

Few-label runs (100, 500 or 2,500 images, repeated to 10,000 per epoch), then predictions and scores with `run_fewlabel.sh`:

```bash
modal run --detach modal_app.py::launch --model segformer --name segformer_b0_n100 --gpu L40S --epochs 10 --jitter 0.7 --minutes 14 \
  --ids "$SOLAR_WORK/solar512/splits/fewlabel_100.txt" --epoch-images 10000
modal run --detach modal_app.py::launch --model yolo --name yolo26n_seg_n100 --gpu L40S --epochs 25 --jitter 0.7 --minutes 20 \
  --ids "$SOLAR_WORK/solar512/splits/fewlabel_100.txt" --epoch-images 10000
FETCH=modal ONNX_ON=modal bash scripts/run_fewlabel.sh segformer_b0_n100 yolo26n_seg_n100
```

`--minutes` is a time guard: the run stops cleanly before it. To continue a finished run with more epochs, add `--extend`.
Afterwards run `finish_baseline.sh` as in [baselines_notes.md](baselines_notes.md). `FETCH=modal` copies the run from the volume first, and
`ONNX_ON=modal` makes the ONNX predictions in parallel containers, once the images are on the volume (`python -m solar.mirage_modal.store --split val --split test --split test_full`).

Three epochs on 3,200 images on each GPU (12 cores, 24 GiB; upper estimates, because worker start-up weighs more in short epochs):

| GPU | USD/h in total | SegFormer-B0, batch 32 | YOLO26n-seg, batch 64 |
|---|---|---|---|
| L4 | 1.50 | 8.1 min, 0.201 USD per epoch | 4.5 min, 0.113 USD |
| A10 | 1.75 | 5.0 min, 0.147 USD | 3.1 min, 0.091 USD |
| L40S | 2.75 | 3.0 min, 0.139 USD | 1.8 min, 0.082 USD |

USD per second = GPU price + cores x 0.0000131 + GiB x 0.00000222 (modal.com/pricing, read 2026-12-25); cost per epoch = that times the seconds.
The L40S is the most expensive per hour and the cheapest per epoch. The bill was higher than this formula for containers without a CPU limit,
which may use more cores than requested, so the training containers have one.

| benchmark run | training cost |
|---|---|
| `segformer_b0` | 2.45 USD |
| `segformer_b0_jit` | 4.44 USD |
| `yolo26n_seg` | 1.94 USD |
| `yolo26n_seg_jit` | 6.18 USD |

All baseline work, with predictions, the data build and discarded runs, was billed about 20 USD.

## Training Mirage

```bash
modal run --detach modal_mirage_train.py::dense --name mirage_enc --minutes 40 \
  --args "--rows 0 --batch 16 --steps 14000 --lr 1e-3 --scope encoder --encoder-delay 3000 --encoder-lr 3e-5 --jitter 0.7"
modal run --detach modal_mirage_train.py::lora --name mirage_lora --perception mirage_enc --minutes 40 --args "--name-all"
modal volume get solar-baselines mirage/runs/mirage_enc "$SOLAR_WORK/mirage/runs/"
bash scripts/mirage_sync_runs.sh mirage_enc      # optional: keeps a local copy of the newest checkpoint while it trains
```

For the benchmark model only the first step ran on Modal; the decoder step ran on a laptop GPU.

## The two extra experiments

The local steps and the meaning of the settings are in [extra_experiments.md](extra_experiments.md); these commands replace its training and photo steps. The few-label commands of the two baselines are [above](#training-segformer-b0-and-yolo26n-seg).

```bash
# Mirage with few labels; the same for 500 and 2500
modal run --detach modal_mirage_train.py::dense --name few_n100 --minutes 25 --ids-file "$SOLAR_WORK/solar512/splits/fewlabel_100.txt" \
  --args "--rows 0 --batch 16 --steps 4000 --lr 1e-3 --scope encoder --encoder-delay 860 --encoder-lr 3e-5 --jitter 0.7"

# Joint run. C is the folder made by scripts/coco_photos.py; --list-only is enough here, the containers download the photos themselves
python scripts/coco_photos.py --out "$C" --list-only
modal run modal_mirage_photos.py --weights "$SOLAR_WORK/mirage/published/mirage.cact" --ids-file "$C/subset.json" --split train2017 --out "$C/answers.jsonl"
modal run --detach modal_mirage_train.py::dense --name mirage_joint --minutes 75 --photos-file "$C/keep_ids.txt" \
  --args "--rows 0 --batch 16 --keep-batch 16 --keep-weight 4 --steps 10000 --lr 1e-3 --scope encoder --encoder-delay 2140 --encoder-lr 3e-5 --jitter 0.7"
modal run --detach modal_mirage_train.py::lora --name mirage_joint --perception mirage_joint --rows-per-source 704 --minutes 40 \
  --photo-answers "$C/answers.jsonl" --args "--name-all"
```

`modal_mirage_photos.py --split val2017` with `--ids-file "$V/subset.json"` and `--out "$V/mirage_joint.0.jsonl"` replaces the `predict` step of the retention check.

## Predicting with Mirage

`modal_mirage.py` runs the steps of `scripts/mirage_predict.py` in many small CPU containers and writes the same
prediction folder. It is for producing predictions quickly. Its `latency_ms` values are **not** benchmark timings;
every row carries `"where": "modal_cpu"` and the host CPU in `extra`.

### Commands

Run from the project root, in an environment with `modal`, `cactus-compute[train]` and `pandas`, after `modal setup`.
`SOLAR512` points at the dataset.

```bash
export SOLAR512=<dataset folder>
# 1. Images, once. Rerun to continue; rows already on the volume are skipped.
python -m solar.mirage_modal.store --split val --split test --split test_full
# 2. Predictions. Rerun the same command after any failure; finished rows are skipped.
modal run modal_mirage.py --arm mirage_base --split val --weights mirage.cact --out preds \
    --keywords "solar panel" --max-containers 40 --max-usd 1.1
# 3. Compare with a local run of the same arm and split.
python -m solar.mirage_modal.compare <local>/mirage_base/val preds/mirage_base/val
```

A fine-tuned arm needs only another `--arm` and `--weights`; the weights file is uploaded on first use.
`--rule`, `--min-score`, `--conf`, `--max-objects` and `--keywords` mean the same as in the local script.
`--max-usd` stops a run when the upper bound of its cost passes the limit (it counts from zero again on a rerun).
Usage and cost of each run are appended to `<out>/<arm>/modal_usage.jsonl`.

### What is uploaded

The volume `solar-mirage-eval` holds RGB images of the rows chosen by `solar/eval/select.py`, as lossless WebP in tar
files, and the `.cact` weights. Masks, labels and the manifest are never uploaded. The worker checks a hash of the
decoded pixels of every image and the SHA-256 of the weights.

The image has Ubuntu 24.04, Python 3.11, `cactus-compute` 4.4.1, numpy 2.4.6, Pillow 13.0.0 and the engine library
(4.2.2). JAX is not needed for inference.

### The same weights give different masks on different machines

The engine's floating-point results depend on the machine. Scores move by only about 0.001, but the text decoder can
then name an object differently ("solar panel array" becomes "building"), and the mask of that object disappears.
I found three causes, each of which changes the output on its own:

| Cause | What I do |
|---|---|
| Kernel set: the engine uses AVX-512 kernels where the CPU has them, AVX2 otherwise | `--kernels avx2` switches the others off in memory after loading the library (`worker.kernels`; tied to the engine's SHA-256, since there is no option for it) |
| CPU vendor: AMD and Intel hosts differ even with the same kernels, probably through the approximate `rcpps`/`rsqrtps` instructions | `--vendor GenuineIntel`: a container on another CPU returns its job and exits |
| Base image: Modal's Debian image and Ubuntu 24.04 differ on the same CPU type and kernels, probably through the maths functions of the C library | Ubuntu 24.04 base image, glibc 2.39 |

The reference is an Intel laptop with AVX2 and glibc 2.39. With all three matched, 200 of 200 val images (120 with
panels) were identical, and later all 7,388 val rows that the local run had finished: mask and instance PNGs, boxes, scores and the full text answer. Thread count (1, 2, 4) made no
difference.

On 300 other val tiles (100 per source, half with panels) I changed one condition at a time:

| Run | Text answers that differ | Masks that differ | Mean mask IoU with the reference run, tiles with a mask in either | Pixel IoU against ground truth (change, 95 % interval) |
|---|---|---|---|---|
| Reference (Intel, AVX2, Ubuntu) | | | | 0.102 |
| AVX-512 kernels | 299 of 300 | 18 of 300 | 0.42 (19 tiles) | 0.107 (+0.005, -0.014 to +0.030) |
| AMD host | 298 | 19 | 0.45 (20 tiles) | 0.109 (+0.007, -0.013 to +0.031) |
| Debian image (glibc 2.41) | 298 | 18 | 0.52 (19 tiles) | 0.109 (+0.007, -0.010 to +0.032) |
| Nothing matched | 298 | 17 | 0.41 (18 tiles) | 0.118 (+0.016, -0.008 to +0.047) |

Few masks change because the published model finds a panel in few tiles. Where it finds one, the mask changes nearly
always. The pooled score moves within its sampling uncertainty, so this is noise rather than a better or worse machine.
`python -m solar.mirage_modal.machine` makes this comparison; `MIRAGE_BASE_IMAGE=debian` selects the Debian image.

Consequences: compare arms only when they were run with the same kernels, vendor and C library, and expect a small
change in Mirage's scores on another machine. `arm.json` records the settings, and a folder refuses a run with others.

### Cost

Prices read 2026-12-25: 0.0000131 USD per physical core-second, 0.00000222 USD per GiB-second, times 1.15 for a broad
region. I use `--region eu`, where 15 of 40 containers were Intel, against 1 of 40 without a region.

| Cores / threads | Images per core-second |
|---|---|
| 1 / 1 | 0.156 |
| 1 / 2 | 0.136 |
| 2 / 2 | 0.146 |
| 2 / 4 | 0.127 |
| 4 / 4 | 0.120 |

One core and one thread is the cheapest (24 images per setting, mixed Intel generations, so small differences are noise).

The full `mirage_base` pass with up to 40 containers, 512 MB each:

| Split | Images | Wall time | USD |
|---|---|---|---|
| val | 7,855 | 27 min | 0.94 |
| test | 7,789 | 27 min | 0.90 |
| test_full | 902 | 7 min | 0.11 |

That is 0.12 USD per 1,000 images, computed from container time. It includes the containers that were rejected for
having the wrong CPU. The images are 5.3 GB as WebP; at 1 to 2 MB/s the upload took longer than the predictions.

### Pitfalls

- Do not edit `modal_mirage.py` or the files it adds to the image while `modal run` is starting: the build stops.
- The plain Ubuntu image has no CA certificates, so the engine download fails until `ca-certificates` is installed.
- `cloud=` could not be pinned on my account; `region=` could.
- A container that rejects a job may be offered it again before it exits, hence the 2 s pause before resending.
- Failed calls and image start-up are not in the printed cost. `modal billing report --for today -r h` has them.
