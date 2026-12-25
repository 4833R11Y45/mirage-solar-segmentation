# Fine-tuning Mirage on solar panels: working notes

A running log, newest entries at the end of the log section. Each fact is marked:

- **[upstream]** documented or readable in the cactus repository, v4.4.0, commit `6712734` (file:line given)
- **[found]** not documented; found here, with how it was checked

Every number on images is from `train`/`val`. `test` is never used for a choice.

## Shift/zoom augmentation (shared by all models)

BDAPPV panels sit in the tile centre, so every training tile is, with **probability 0.7**, zoomed and shifted (`solar/mirage/augment.py`, `--jitter 0.7`):

- **Zoom** `z`: log-uniform in **[0.75, 1.333]**, about the tile centre
- **Shift**: independent uniform in **[-160, +160] px** for x and y
- **Border**: mirrored (`BORDER_REFLECT_101`) for image and mask; image bilinear, mask nearest
- Applied after the 90-degree rotation/flip and the colour change, once per sample and epoch

The off-centre test uses a fixed 96 px shift, defined once in `solar/eval/shift.py`.

## Setup

| Package | Version |
|---|---|
| Python | 3.11 |
| cactus-compute | 4.4.1 (engine 4.2.2); only `cactus/__init__.py` differs from the 4.4.0 source |
| jax / jaxlib / jax-cuda12-plugin | 0.10.2 |
| flax / optax | 0.12.8 / 0.2.9 |
| numpy / pandas / opencv-python-headless | 2.4.6 / 3.1.2 / 5.1.0 |
| CUDA (pip wheels) | cuda12 12.9, cuDNN 9.29 |
| Machine | WSL2, 12 logical CPUs, 12 GB RAM, RTX 3050 Laptop 6 GB |

```bash
export SOLAR_WORK=/path/to/work        # holds solar512/ (dataset), mirage/, preds/, results/
export CACTUS_TELEMETRY=0              # the CLI sends a usage event otherwise [upstream: cactus/cli/__init__.py:46]
python scripts/mirage_fetch.py         # published weights, pinned commit, checksums
python scripts/mirage_export_map.py    # self-test of the export route, no GPU
```

- `Mirage()` without `weights=` contacts Hugging Face on every start, so always pass `weights=`. **[found]** read in `agent/fetch.py` (`_register_download`).
- The official trainer also contacts it, for the published `.cact` it copies. `HF_HUB_OFFLINE=1` once the files are cached should avoid this; **not tested here**.

## What the official fine-tune does, and does not

```bash
cactus mirage finetune train.jsonl validation.jsonl test.jsonl
cactus mirage build --lora checkpoints/mirage_lora.safetensors --out my.cact
```

- LoRA on the decoder only. The encoder and the detection, mask and text heads stay frozen. **[upstream]** upstream usage reference, line 242
- So it learns names and text, not boxes, scores or masks. **[upstream]** upstream usage reference, line 248
- A labelled box is used only if a frozen-head detection overlaps it at IoU 0.5; otherwise it trains as a region with no box. **[upstream]** `model/mirage_finetune.py`, `render()`
- Why this matters here: the stock head proposes a matching box for only 19% of panel instances (600-image val subset). No decoder training can recover the rest. **[found]** `scripts/mirage_eval_dense.py`
- The final "F1 of the expected lines" uses the published head. If you changed the head, ignore it. **[found]** it read 3.2% for a model whose merged archive works.

## Engine facts

| Topic | Fact | Source |
|---|---|---|
| bbox | `[x0,y0,x1,y1]`, 0-1000, relative to the original image, not the padded canvas | [found] checked on 512x256, 500x300, 1024 and 100 px inputs |
| Input size | long side scaled to 512, padded bottom/right with grey 128 | [upstream] `model/mirage.py`, `letterbox()` |
| `mask_format` | `largest` (default), `merged`, `polygons`, `bitmap` | [found] from the engine's error text |
| `bitmap` | `{"size":[H,W],"counts":[...]}`: uncompressed run lengths, **column-major**, background run first | [found] `solar/mirage/decode.py` |
| Use `bitmap` for scoring | polygons drop holes and reached IoU 0.895 against `bitmap` | [found] one image only |
| Settings that exist | `sections, fields, conf, text_conf, max_objects, max_text_lines, max_tokens, mask_format, nms, form` | [upstream] upstream usage reference, line 46 |
| Misspelt settings | silently ignored: `bogus=1` is accepted | [found] |
| `conf` | behaves as 0.3 by default | [found]; the trainer uses the same cutoff, [upstream] `model/mirage.py:16` |
| `max_objects` | cuts proposals before decoding, so it can change names | [found] |
| Repeated boxes | one detection can be listed twice; drop repeats | [found] |
| Which boxes come back | only detections the decoder mentions, not every proposal | [found] 65 of 86 proposals on 50 val images |
| Threads | `cactus.agent.runtime.set_threads(n)` **before** creating `Mirage`; later calls had no visible effect | [found] |
| Many processes | use 1 thread each; 3 processes x 4 threads took 6-9 s per image | [found] |

### Mask head (not in the Python package)

Masks come from 32 prototypes on a 128x128 grid, combined with coefficients read at the box-centre cell of the 64x64 grid.
Values outside the box are zeroed, then upsampled bilinearly, thresholded at 0.5 and clipped to the box. The idea is described in Cactus's
instance-segmentation blog post; the exact maths is rebuilt in `solar/mirage/model.py`. **[found]** engine boxes equal mine to within
1/1000, scores within 0.005, median mask IoU 0.994 (`scripts/mirage_check_export.py`, trained head, 50 val images).

Interpolate probabilities and threshold afterwards. Resizing a boolean mask bilinearly makes it grow.

The 4 px grid is not the bottleneck. Best possible pooled IoU with perfect prototypes is 0.97-0.98; only instances of 8 px or less suffer
(0.71-0.86). **[found]** `scripts/mirage_mask_ceiling.py`

### Where the weights sit in the `.cact`

`python scripts/mirage_export_map.py` prints the full table. Summary **[found]**, located by exact bytes, never by guessed index:

| Checkpoint leaves | Tensor index | Stored as |
|---|---|---|
| `dense/*` (detection + mask head, 274k values) | 736-770 | FP16, except `out/kernel` 752, `bias` 753, `protos` 762, `coef` 770: FP32 |
| `stem/*`, `body_*`, norms, gates | 319-540, 721-735 | FP16 |
| `top_*/self_attn/*_proj/kernel` (60 matrices) | 542-711 | 2-bit |
| rest of `top_*` | 541-720 | FP16 |
| `slot_proj/kernel` | 771 | FP16 |

- `overwrite_tensors(path, {index: tensor})` writes in place and refuses a tensor whose dtype, shape, byte count, group or bits differ. **[upstream]** `model/export.py:547`
- It cannot tell a wrong index of the same shape. That is why `solar/mirage/cact.py` first proves each location: the published value, re-encoded, must match the bytes already there.
- Writing all published values back changes 2 of 21,611,043 bytes, both from ties in the 2-bit packer. `top_11/attn_gate` cannot be located uniquely (another stored scalar is equal), so it stays frozen.
- The full-precision checkpoint has 54.1M values; the deployed file has 51.26M. The training-only `mtp` and `name` blocks account for the difference.

### Browser build

`cactus.js` + `cactus.wasm`, single-threaded. Exports used: `cactus_load(ptr, BigInt length)`, `cactus_models()`,
`cactus_describe(rgb, width, height, options_json, language, keywords, out, capacity)`, `cactus_last_error()`; strings are NUL-terminated UTF-8.
The call blocks, so run it in a Web Worker. No ONNX exporter was found. **[found]** run in headless Chromium with the published weights;
a fine-tuned `.cact` works there too, see "Speed on a laptop CPU".

## The route that works

1. **Train the dense head** (heat, size, offset, masks) from the published checkpoint with panels as the only positives.
2. **Then train the decoder LoRA against the new head**, so it learns to point at the new detections.
3. **Merge both**: the official build starts from the published archive, so the head tensors must be written again afterwards.

This gives up Mirage's general abilities on purpose.

```bash
python scripts/mirage_train_dense.py --name head_v2 --scope head --rows 6000 --steps 4000
python scripts/mirage_check_export.py "$SOLAR_WORK/mirage/runs/head_v2" 50      # engine against JAX
python scripts/mirage_make_jsonl.py --out "$SOLAR_WORK/mirage/lora/pilot"
python scripts/mirage_lora.py --name lora_head_pilot --data "$SOLAR_WORK/mirage/lora/pilot" --perception "$SOLAR_WORK/mirage/runs/head_v2"
bash scripts/mirage_predict_arm.sh mirage_head_lora "$SOLAR_WORK/mirage/lora/lora_head_pilot/mirage.cact" 5 --note "how settings were chosen"
```

Measured on the busy machine above, so treat the times as upper bounds:

| Step | Time | Memory |
|---|---|---|
| Head, batch 8 | 0.25 s/step, 4000 steps in ~18 min | 1.4 GB GPU peak |
| Head + encoder, batch 8 as 2x4 | ~0.5 s/step | 2.1 GB peak reported; batch 8 in one piece ran out of memory (JAX's default limit) |
| LoRA data preparation | 0.08 s/row | official: whole encoded set in RAM (~0.7 MB/row); mine: on disk |
| LoRA, batch 16 | ~0.3 s/step, plus several minutes of compilation | 3.9 GB GPU |

### Label format that works

One JSONL line per image, answer in `describe()` shape (`solar/mirage/labels.py`). The scene line is generated first, so it doubles as a yes/no answer:

```json
{"image": "...", "answer": {"reasoning": "Looking for solar panels.", "scene": {"solar panels": "present", "count": "1"},
 "objects": [{"id": 1, "name": "solar panel", "bbox": [449, 439, 553, 572], "description": {"size": "medium"}}]}}
```

- Give every row a short fixed `reasoning`. Without one, the trainer runs the CPU engine on every image to get Mirage's own (`model/mirage_finetune.py:206`, **[upstream]**), and the tuned model keeps writing long traces.
- Make row counts multiples of the batch size. A partial last batch triggers a second compilation of several minutes that looks like a hang. **[found]**
- `count` on objects is ignored by the trainer (**[upstream]** upstream usage reference, line 248), so the count goes in `scene`.

## Log

### Dead ends

- **Base model with better settings.** `keywords=["solar panel"]` raised pooled IoU from 0.014 to 0.068 on 300 val images; lower `conf` did not help (0.065). Not usable.
- **Teacher distillation to keep the other classes.** Dropped before training: the goal is a panel specialist.
- **Encoder and head trained together from the start** (encoder LR 1e-4, one shared gradient clip): worse than head-only at equal steps, IoU 0.482 against 0.681. Encoder gradients had norms in the hundreds and used up the shared clip. What works instead: start from the trained head, encoder LR 1e-5, one clip per group (`enc_cont` below).
- **New head with the stock decoder.** The box is right but the name is not (a panel was called "pool"), and it takes ~12 s per image under load. The LoRA step is needed.
- **Panel direction as a label.** BDAPPV's azimuth mixes conventions; only 58-67% agree with the mask's axis within 10 degrees.
- **Seeded random val subsets.** A dataset fix reshuffled half of the rows. The ids are now frozen in `solar/mirage/val_subsets.json`.
- **`write_checkpoint` on a checkpoint without `format_version`** stores the text "None", which `read_checkpoint` cannot parse. Drop empty fields first (`scripts/mirage_lora.py`).
- **Pip-installed trainer with thousands of rows on 12 GB RAM**: 3,000 rows used 6.7 GB. `scripts/mirage_lora.py` replaces its `prepare()` with a disk-backed one.

### Pilot results, 600 val images (200 per source, half with panels)

Every proposal above a threshold chosen on 300 other val images counts as a panel; no ground truth is used in the selection.

| Weights | google | ign | bradbury | all | note |
|---|---|---|---|---|---|
| stock head | 0.014 | 0.003 | 0.002 | 0.007 | fires on every negative image |
| head, 4000 steps (`head_pilot`) | 0.790 | 0.435 | 0.511 | 0.681 | before the label refresh |
| head, 4000 steps (`head_v2`) | 0.785 | 0.361 | 0.526 | 0.651 | refreshed labels, different sample of rows |
| `head_v2` + 3000 steps (`head_cont`) | 0.788 | 0.426 | 0.497 | 0.675 | |
| `head_v2` + 3000 steps with encoder (`enc_cont`) | 0.818 | 0.530 | 0.524 | 0.721 | control is `head_cont`: same rows, steps, head LR |
| head + encoder together (`enc_pilot`) | 0.545 | 0.378 | 0.350 | 0.482 | before the label refresh |

Pooled IoU leans on a few large installations: the five largest tiles hold 29-49% of the panel pixels per source.
Differences of ~0.03 between runs are within what a different training sample produced (`head_pilot` against `head_v2`).

### Warning: BDAPPV panels sit in the tile centre

The largest panel's centre is within 64 px of the tile centre in 95% of Google and 73% of IGN positives (chance: 6%; Bradbury: 6%).
Any model trained on these tiles can learn the position instead of the panel. Test: `scripts/mirage_centre_bias.py`.

Shifting the same val tiles by 96 px (mirrored borders) lowers `head_cont` from 0.788 to 0.598 on Google and from 0.99 to 0.69 in positive
tiles found, so position is partly learned. Bradbury, which is not centred, also drops (0.498 to 0.377), so part of the loss comes from the shift itself.
A fixed central box that ignores the image scores 0.198 IoU on Google tiles. `--jitter` (random zoom and shift) is the planned remedy, not yet measured.

### Exporting a trained encoder

`enc_cont` changes the 2-bit attention matrices. Training uses the straight-through quantiser (`cq_ste`, 2 bits), and the packed file agrees with the
JAX forward: 19 of 19 engine boxes matched, scores within 0.004, median mask IoU 0.999 on 16 val images.

```bash
python scripts/mirage_train_dense.py --name head_cont --scope head --rows 6000 --steps 3000 --lr 3e-4 --init "$SOLAR_WORK/mirage/runs/head_v2" --seed 1
python scripts/mirage_train_dense.py --name enc_cont --scope encoder --accumulate 2 --rows 6000 --steps 3000 --lr 3e-4 --encoder-lr 1e-5 --init "$SOLAR_WORK/mirage/runs/head_v2" --seed 1
```

### The complete model through the engine

`head_v2` + LoRA (3,000 rows, 3 epochs), engine output, 600 val images: IoU 0.547 (google 0.599, ign 0.390, bradbury 0.523), presence answer right
on 88%, exact count right on 64% of positives. The head alone gives 0.651: the decoder names only 422 of 605 proposals. It drops
false ones (75 to 44 on negatives) but also real ones, and three large installations account for 74% of the lost pixels.

### LoRA variants through the engine (600 val images, 3,168 training rows, 3 epochs)

| Model | pooled IoU | mean IoU per positive image | presence right | exact count right (positives) |
|---|---|---|---|---|
| official route: stock head + LoRA | 0.000 | 0 | 83% | 62% |
| `head_v2` + LoRA (3,000 rows) | 0.547 | 0.567 | 88% | 64% |
| `enc_cont` + LoRA | 0.532 | 0.574 | 90% | 58% |
| `enc_cont` + LoRA with `--snap` | 0.558 | 0.575 | 91% | 65% |
| `enc_cont`, all proposals above 0.4, no decoder (JAX) | 0.721 | 0.594 | - | - |

- **The official route returned no boxes and no masks.** 2,732 training boxes matched no stock detection, so the decoder learned to report every panel as a region without a box.
- The three specialised LoRA models cannot be ranked: the paired bootstrap intervals of their differences include zero.
- With the encoder, the head's pooled IoU rises by 0.011 to 0.097 (95% interval); the per-image gain (-0.009 to 0.034) is not established.
- The decoder names 438-441 of the 565 proposals of `enc_cont`. This is the largest loss left in pooled IoU, and `--snap` (label every detection lying on a panel) did not fix it.
- Tiles shifted by 96 px: `enc_cont` falls from 0.818 to 0.572 on Google, so training the encoder does not remove the centre dependence.

### The decoder fix: list every detection (`--name-all`)

Training labels name every detection of the trained head as "solar panel", right or wrong; a score cut-off (0.4, chosen on the tune rows) filters afterwards.
On `enc_cont`, same 3,168 rows: the engine returns 561 of 565 detections and reaches **0.725** pooled IoU, equal to the head's own 0.721 and above `--snap` (0.558; 95% interval of
the gain +0.045 to +0.324). The model still answers presence (91% right) and count. Predict with `--rule all --min-score 0.4`.

Looking for a detections-only call instead: none found. The library exports 14 functions and only `cactus_describe` takes an image; `fields` and `sections` filter
after decoding (same 13 of 16 boxes); `max_tokens` 1 returns nothing; every shape tried for a box field in `form` was rejected (it is not documented beyond the name `x-source`).

### Modal

- Same run on the laptop GPU and an L40S: losses agree within 1e-4 for 50 steps, as two laptop runs do; then they drift apart (0.3% at step 200, under 1% median after step 1000). Final recall at 0.3 is equal (0.656).
- Real encoder steps take 0.11-0.14 s at batch 16, not the 0.07 s of the synthetic test below. A time guard set from it would have cut the runs short.

`modal_mirage_train.py` runs the same scripts. Measured with `::speed` (synthetic batches): L40S, batch 16, head 0.032 s/step, with encoder 0.069 s/step;
A10 is 2.4 times slower at 0.64 of the price, so the L40S is cheaper per tile.

### Stage 2: all training rows (39,546), L40S, batch 16, head LR 1e-3, seed 0

```bash
modal run --detach modal_mirage_train.py::dense --name s2b_enc3e5_jit --minutes 40 \
  --args "--rows 0 --batch 16 --steps 14000 --lr 1e-3 --scope encoder --encoder-delay 3000 --encoder-lr 3e-5 --jitter 0.7"
python scripts/mirage_lora.py --name lora_s2b_enc3e5_jit --name-all --data "$SOLAR_WORK/mirage/lora/pilot2" --perception "$SOLAR_WORK/mirage/runs/s2b_enc3e5_jit"
bash scripts/mirage_pilot_engine.sh lora_s2b_enc3e5_jit "$SOLAR_WORK/mirage/lora/lora_s2b_enc3e5_jit/mirage.cact" report 6 --rule all --min-score 0.35
```

| Run | steps | cut-off | engine IoU | per positive tile | head only (JAX) | head only, shifted 96 px |
|---|---|---|---|---|---|---|
| encoder 3e-5, jitter 0.7 | 14,000 | 0.35 | 0.768 | 0.655 | 0.769 | 0.736 |
| encoder 1e-5, no jitter | 14,000 | 0.40 | 0.766 | 0.653 | 0.765 | 0.691 |
| encoder 1e-5, jitter 0.7 | 14,000 | 0.50 | 0.721 | 0.597 | 0.728 | 0.681 |
| head only, jitter 0.7 | 18,000 | 0.35 | 0.702 | 0.620 | 0.693 | 0.646 |

- The first two tie on normal tiles (95% interval of the pooled difference -0.019 to +0.018). The first is better off-centre (+0.012 to +0.081), so it is the one to use.
- The cut-off comes from 300 tune tiles and varies between runs (0.35 to 0.50), which adds noise to the comparison.
- With jitter and all rows, shifted Google tiles score 0.811, against 0.572-0.598 in the pilots (fewer rows, no jitter).
- Three encoder jobs were first started with a time guard that was too short, then stopped and started again with 14,000 steps.

### Stage 2b: full val, cut-off, off-centre tiles

- Runner check: `modal_mirage.py` (AVX2 kernels, Intel, Ubuntu 24.04) and the local machine wrote identical masks for 600 of 600 val tiles.
- Encoder 3e-5 with jitter, engine, 400 BDAPPV val tiles shifted 96 px: Google 0.811, IGN 0.556, pooled 0.761, the same as the head alone in JAX.
- Full val (7,855 tiles), predicted once with `--rule all --min-score 0`, then `scripts/mirage_cutoff.py sweep <arm folder>`: cut-off 0.40, mean of the three sources 0.610, pooled IoU 0.706 (Google 0.776, IGN 0.586, Bradbury 0.468). This is lower than on the 600-tile subset, which has 200 tiles per source.
- A second seed of the same run (14,000 steps) scores 0.760 against 0.768 on the 600 tiles: a tie (95% interval of the difference -0.007 to +0.021).
- **Higher encoder rates are worse.** 28,000 steps with jitter, best cut-off per run, JAX head on the same 600 val tiles:

| Encoder rate | steps | pooled IoU | shifted 96 px | difference to 3e-5, 95% interval |
|---|---|---|---|---|
| 3e-5 (seed 0) | 14,000 | 0.769 | 0.736 | |
| 6e-5 | 28,000 | 0.570 | 0.529 | 3e-5 better by 0.049 to 0.358 |
| 1e-4 | 28,000 | 0.661 | 0.583 | 3e-5 better by 0.038 to 0.172 |

  The two also trained longer, so rate and length are not separated here. Loss jumps up within a few hundred steps of the encoder starting to move (step 3,000), or later, and does not fully come back. Two runs with equal settings and seed can differ clearly after that point. They went no further than the head: no LoRA, no engine predictions.
- **Final arm:** `mirage_ft` = encoder 3e-5 with jitter, seed 0, `--rule all --min-score 0.4`, fixed on val before any test scoring. At 0.425 pooled val IoU is 0.707 instead of 0.706, a tie; 0.40 has the better mean of sources.

### Stopping and resuming

- On any machine: `mirage_train_dense.py` saves the weights and the full state (optimiser, step, averaged weights) every 2,000 steps (`--eval-every`). Run the same command with `--resume` to continue. The order of tiles and augmentations depends on seed and step only, so it carries on where it was. Other settings or tiles are refused.
- Checked with a hard kill: the first resumed step had loss 8.816 against 8.815 without the kill. Runs are not repeatable bit by bit on a GPU, killed or not.
- On Modal: `modal_mirage_train.py` copies each save to the volume and continues from it when the same command is given again. `scripts/mirage_sync_runs.sh <run> ...` keeps a local copy. The saving was used in two real jobs; continuing inside a Modal job is not tested.

### Speed on a laptop CPU

i5-13420H, idle, fine-tuned model, RGB array to mask, median per 512 px tile after a warm-up, engine 4.2.2, cactus-compute 4.4.1:

| Where | threads | median ms | p90 ms | tiles |
|---|---|---|---|---|
| native | 1 | 2,640 | 2,673 | 100 |
| native | 4 | 897 | 947 | 100 |
| native | 12 | 688 | 723 | 100 |
| Chromium, WebAssembly | 1 | 911 | 924 | 40 |

- **[found]** With one thread, the browser build is 2.9 times as fast as the native library on the same tiles. Its masks match the native ones (24 differing pixels over 40 tiles). The cause was not looked into.
- Asking for `sections: ["objects"]` only does not make the native engine faster.
- Commands: `scripts/bench_cpu.py --arm mirage_ft` (4 threads: `--worker 4` with `OMP_NUM_THREADS=4`), `scripts/mirage_bench_browser.py --arm mirage_ft --engine <folder with cactus.js and cactus.wasm>`.

### Final result on test (7,789 tiles; settings fixed on val beforehand)

| | IoU (95% interval) | F1 | Google | IGN | Bradbury | off-centre Google / IGN | instance F1 | 12 complete GeoTIFFs, IoU |
|---|---|---|---|---|---|---|---|---|
| published weights | 0.071 (0.056-0.089) | 0.132 | 0.084 | 0.062 | 0.004 | 0.058 / 0.041 | 0.034 | 0.000 |
| `mirage_ft` | 0.763 (0.743-0.780) | 0.865 | 0.832 | 0.674 | 0.430 | 0.772 / 0.654 | 0.772 | 0.285 |

- Fine-tuning takes the model from unusable to useful on rooftop photos. It stays behind the SegFormer-B0 and YOLO26n arms, see `comparison__test.md`.
- The weak spot is Bradbury, above all complete GeoTIFFs: precision 0.370, recall 0.553, and 14.2% of the empty tiles get a false panel.
- Order: `mirage_cutoff.py apply` and `record` for val, `evaluate.py --split val --select-presence`, predict test / test_full / test with `--shift`, `mirage_cutoff.py record`, then `evaluate.py --split test`, `evaluate_shift.py`, `evaluate_published.py` with every arm (its table holds only the arms given), `compare.py`.
- `test` and the off-centre tiles were predicted locally, val and the GeoTIFF tiles with `modal_mirage.py`; both gave identical masks on 600 val tiles.

### Training form against deployable form

Same trained perception weights, two ways to run them. Both cut-offs were chosen on full val by the same rule, both came out at 0.40.

| | `mirage_ft_jax` | `mirage_ft` |
|---|---|---|
| Runs in | JAX, GPU | Cactus engine, CPU |
| Contains | encoder and dense head: 8,090,551 values, 32.4 MB as float32 | complete model with text decoder: 51,258,312 parameters, 21.6 MB |
| 60 attention matrices (4.5M values) | 2-bit, applied in the forward pass from float32 values | 2-bit, packed |
| Other encoder and head weights | float32 (values taken over unchanged from the published file: FP16) | FP16, four head tensors FP32 |
| Which detections count | every head proposal at or above the cut-off | every detection the decoder lists (`--name-all` LoRA), at or above the cut-off |
| Test IoU (95% interval) | 0.768 (0.749-0.785) | 0.763 (0.743-0.780) |
| Google / IGN / Bradbury | 0.836 / 0.674 / 0.450 | 0.832 / 0.674 / 0.430 |
| 12 complete GeoTIFFs | 0.289 | 0.285 |

- **This pair does not measure quantization.** Training already runs through the 2-bit quantiser, so both use 2-bit attention weights. It measures the runtime, the FP16 rounding and the decoder step together. No unquantised fine-tuned model was trained.
- The cost of deployment is small: 0.0005 to 0.0105 IoU (95% interval of the paired difference). The masks of the two agree at pooled IoU 0.981 on test.
- Commands: `mirage_predict_jax.py --run <run> --arm <arm> --split val --min-score 0.3`, `mirage_cutoff.py sweep`, then again with the chosen `--min-score` for each split.

**ONNX.** The released tooling cannot export it: `cactus mirage build` writes `.cact` only, and cactus-compute 4.4.1 has no ONNX code. A third-party JAX converter might handle encoder and head alone, but that is untested, would leave out the decoder, and standard ONNX tools would not keep the packed 2-bit format.

## Does Mirage have an edge elsewhere?

### Few labels: rules, written before any of these runs

- Training tiles: `splits/fewlabel_{100,500,2500}.txt`, nested, same source and panel shares as the full training set.
- Same recipe as the final arm: head and encoder 3e-5 from the published weights, jitter 0.7, batch 16, head rate 1e-3, seed 0.
- **Length: 4,000 steps for every size**, whatever the result, with the last weights used. 4,000 steps is what the first head pilot needed. The encoder starts at step 860, the same fraction of the run as before (3,000 of 14,000).
- Cut-off chosen on full val by the usual rule, then one test score. Full val has 7,855 labelled tiles, so the cut-off is better chosen than a user with 100 labels could manage.
- Scored in the JAX form. The engine form follows only for the size where Mirage does best against the other models.

### One file, several tasks: design, written before the run

The solar file is a specialist by design: panels were the only positives and every decoder answer was about panels. To test whether one file can do both, I train once more from the published weights and rehearse the old abilities:

- **Detector.** Every step has 16 solar tiles with the usual loss and 16 ordinary photos (4,000 random images of COCO train2017, random square crops). On the photos there are no labels: the encoder features and all head outputs must match the published model's own (`solar/mirage/keep.py`, weight 4). 10,000 steps, the encoder starts at step 2,140, other settings as in the final arm.
- **Decoder.** LoRA on 2,112 solar tiles (every detection named "solar panel") and 1,056 of those photos with the published model's own `describe()` answers.
- **Solar score.** Detections named as panels count (`--rule names`), since this file also reports other objects. Cut-off on full val.
- One run, no tuning. The check on ordinary photos uses 500 images of COCO val2017, which are in neither training set.

### Few labels: results

Pooled IoU on test, scored once per model (full table with intervals: `results/fewlabel__test.md` in the work folder, written by `scripts/fewlabel_table.py`):

| training tiles | Mirage, detector only (JAX) | Mirage, engine | SegFormer-B0 | YOLO26n-seg | Mirage cut-off | Mirage val IoU |
|---|---|---|---|---|---|---|
| 100 | 0.552 (0.523-0.577) | not run | 0.622 | 0.525 | 0.225 | 0.467 |
| 500 | 0.661 (0.630-0.685) | not run | 0.739 | 0.679 | 0.40 | 0.617 |
| 2,500 | 0.721 (0.699-0.743) | 0.730 (0.711-0.747) | 0.783 | 0.728 | 0.425 (engine 0.40) | 0.669 (engine 0.667) |
| 39,546 | 0.768 (0.749-0.785) | 0.763 (0.743-0.780) | 0.829 | 0.833 | 0.40 | 0.706 |

- **Mirage has no few-label edge.** SegFormer-B0 is better at every size, and the paired 95% interval of the difference excludes 0 each time.
- Against YOLO26n-seg it is closer: with 100 tiles Mirage is ahead by 0.009 to 0.045 pooled IoU, but on val it is slightly behind (0.467 against 0.474), and on the mean of the three
  sources there is no clear difference. With 500 and 2,500 tiles the pooled difference is not clear either, though with 500 YOLO26n-seg is ahead by 0.033 to 0.074 on the mean of the sources. With all labels YOLO26n-seg is well ahead.
- 2,500 was the size where Mirage came closest to the other two on val, so I built the engine form for that size only (LoRA with `--name-all --ids-file`, on the same 2,500 tiles).
- One subset and one seed per size. The cut-off uses 7,855 labelled val tiles, which nobody with 100 labels has. All three models have this advantage.

**The official route with few labels.** I ran `cactus mirage finetune` unchanged (3 epochs, its defaults) on the 100 and 500 tiles and scored 600 val tiles through the engine, counting objects named as panels:

| | pooled IoU | tiles with panels where one is found | text says correctly whether there are panels |
|---|---|---|---|
| published file | 0.039 | 9% | - |
| official route, 100 tiles | 0.015 | 20% | answers still in the general style |
| official route, 500 tiles | 0.000 (no boxes at all) | 0% | 73% (always guessing gives 50%) |
| my route, 100 tiles (JAX) | 0.430 | 82% | - |

So it can teach the text answer "panels: present", but not where they are: the detector is frozen. I did not score it on test.

### One file, several tasks: results

General abilities on 500 photos of COCO val2017 (3,645 labelled boxes), default `describe()`, scored by `scripts/mirage_retention.py`:

| | published | solar only (`mirage_ft`) | joint (`mirage_joint`) |
|---|---|---|---|
| photos with a detection | 99.4% | 34.4% | 97.4% |
| detections per photo | 10.1 | 0.8 | 15.0 |
| box recall at IoU 0.5, any name | 0.335 (0.309-0.362) | 0.003 (0.001-0.005) | 0.426 (0.401-0.454) |
| box recall, right name | 0.205 (0.186-0.225) | 0.000 | 0.199 (0.178-0.220) |
| share of detections with a COCO name that are correct | 0.332 | 0 | 0.176 |
| different names used | 620 | 1 | 457 |
| **Solar val, pooled IoU** | 0.061 | 0.706 | 0.626 |
| **Solar test, pooled IoU** | 0.071 (0.056-0.089) | 0.763 (0.743-0.780) | 0.635 (0.592-0.675) |
| Solar test: Google / IGN / Bradbury | 0.084 / 0.062 / 0.004 | 0.832 / 0.674 / 0.430 | 0.703 / 0.523 / 0.334 |
| Solar test, instance F1 | 0.034 | 0.772 | 0.724 |

COCO names are matched with a fixed synonym table (in the script), so recall with the right name is a lower bound for all three files. Not every object in the photos is labelled, so correct shares are low for all.

The first five photos of the fixed subset, not picked by eye:

| photo | published | solar only | joint |
|---|---|---|---|
| 139 | living room, warm; television, fireplace, 11 chairs, dining table | "solar panels: none" | living room, warm, cozy; fireplace (19 times), armchair, 3 windows, rug |
| 285 | outdoors, green grass; dog, ears, eye, nose | "solar panels: none" | grassy field; dog, ears, eyes, nose |
| 1000 | park, sunny; 10 children, tent, ball, bag | "solar panels: present, 2" | park, sunny; child (46 times) |
| 1353 | room, wooden floor; 5 children, drum, chair | "solar panels: present, 1" | indoor room, wooden floor; 7 girls, boy, 2 drums, chair |
| 1761 | bridge over water, overcast; 2 airplanes, bridge, 4 persons | "solar panels: none" | bridge, overcast; 2 airplanes, bridge, 4 persons, 2 buildings |

- **The solar-only file forgets everything else.** It answers every photo with the panel template and sees panels in a third of them.
- **Rehearsal brings the general abilities mostly back.** Scene descriptions are sensible again and recall with the right name is the same as before. The cost is repetition:
  the same object is reported many times, so the share of correct detections is halved.
- **It costs solar accuracy.** The joint file loses 0.085 to 0.174 test IoU against the solar-only file (95% interval, paired). Two parts, seen on the 600 val tiles: the joint detector
  alone reaches 0.689 in the JAX form, and through the engine 0.599, because the decoder does not name every panel. The solar-only file reaches 0.780 there.
- The solar-only file had 14,000 steps and the joint one 10,000, one run each, so not all of the loss is due to sharing.

**What this shows:** one 21.6 MB file can segment panels at 0.635 IoU and still describe ordinary photos about as well as the published file, apart from the repetitions. A dedicated
model of a few MB does the panel part much better (0.83). **What it does not show:** that Mirage can learn a second *new* task next to panels. I had no second task with labels; I only
measured whether it keeps what it could already do. Text reading and the relations between objects were not scored.

## Quick try-out

`bash scripts/mirage_quick.sh` runs every step on a small dataset (`build_solar512.py --sample`): published weights, 400 training steps, engine check, LoRA, prediction of 48 val and 48
test tiles, cut-off, scoring. It took 31 minutes on my laptop while other jobs were using it. The scores mean nothing.

- `--limit N` in `mirage_predict.py`, `mirage_predict_jax.py`, `mirage_cutoff.py sweep|record` and `evaluate.py` selects the same N tiles (`solar.eval.select.subset`). Without it, the cut-off sweep still insists on all of val.
- The 900 val tiles I used to compare runs are listed by id (`solar/mirage/val_subsets.json`). If a dataset lacks any of them, the scripts warn and draw report and tune tiles from its own val split, with no installation in both.
- The step count must be above 200 plus `--encoder-delay`, because the learning rate warms up for 200 steps.
