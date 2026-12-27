# SegFormer-B0 and YOLO26n-seg: how the baselines were made

Two small models are fine-tuned on the same images, scored by the same harness and timed the same way as Mirage.
This page gives every command, the settings and the reasons, and what did not work.

| | starting weights | parameters in use | licence |
|---|---|---|---|
| SegFormer-B0 | `nvidia/segformer-b0-finetuned-ade-512-512` | 3,714,401 | NVIDIA Source Code License for SegFormer: **non-commercial only, and this extends to derivatives such as the fine-tuned weights** |
| YOLO26n-seg | `yolo26n-seg.pt` (COCO) | 2,703,783 | **AGPL-3.0** (code and weights); closed-source use needs an Ultralytics Enterprise licence |

## 1. Environment

```bash
conda create -n solar_baselines python=3.11 -y && conda activate solar_baselines
pip install -r requirements_baselines.txt
pip install --no-deps ultralytics==8.4.255 ultralytics-thop==2.2.7
playwright install --with-deps chromium          # browser benchmark only
```

- `--no-deps`: Ultralytics otherwise installs `opencv-python` next to `opencv-python-headless`; the two overwrite each other's `cv2`.
- Separate from the dataset/Mirage environment: PyTorch's CUDA 13 packages replace shared libraries (`libcudnn.so.9` and others)
  that JAX loads from the same place, which breaks JAX on the GPU.
- Data, runs, predictions and results go to `$SOLAR_WORK`, see the README.

## 2. Data

Build the dataset as in the README. Training uses `train` (39,546 images) and selects the epoch on `val` (7,855); `test` (7,789) and the
12 complete GeoTIFFs of `test_full` are only predicted and scored. `solar/baselines/data.py` refuses to open any other split for
training. Rows with doubtful labels (`suspect_negative`) or without imagery (`no_imagery`) are left out for every model.

## 3. Training

One NVIDIA GPU. The benchmark runs used rented GPUs through the optional scripts in [modal.md](modal.md); they call the same training code.

```bash
python scripts/train_segformer.py --out "$SOLAR_WORK/runs/segformer_b0_jit" --epochs 40 --batch 32 --jitter 0.7 --workers 8
python scripts/train_yolo.py --out "$SOLAR_WORK/runs/yolo26n_seg_jit" --layout "$SOLAR_WORK/yolo_layout" --epochs 100 --batch 64 --jitter 0.7 --workers 8
```

The batch sizes are those of the benchmark and need about 10 GB of GPU memory. Memory grows roughly linearly with the batch, so on a 6 GB card
use `--batch 16` for SegFormer (just fits) and start with `--batch 16` for YOLO (only batch 4 was tried); this changes the training slightly and I have not measured its effect on the scores.

On the laptop (RTX 3050, 6 GB) SegFormer-B0 trained at 34 images/s with batch 16 (1,600 images) and YOLO26n-seg at 21 images/s with batch 4 (800 images).
That gives about 20 and 31 minutes per epoch, so about 14 hours for 40 and 2 days for 100 epochs. The full runs were not made there.

Runs used in the benchmark (one NVIDIA L40S, 12 cores, 24 GiB, all 39,546 train rows, seed 0; val rows only for choosing the epoch and threshold):

| run | jitter | epochs | batch | time | GPU memory |
|---|---|---|---|---|---|
| `segformer_b0` (short) | no | 22, best 18 | 32 | 53 min | 9.4 GB |
| `segformer_b0_jit` | 0.7 | 40, best 36 | 32 | 96 min | 9.4 GB |
| `yolo26n_seg` (short) | no | 32 | 64 | 42 min | 8.6 GB |
| `yolo26n_seg_jit` | 0.7 | 100 | 64 | 134 min | 10 GB |

Epochs are counted from 0. `--max-minutes` stops a run cleanly after the last epoch that fits; it can be continued.

Settings and reasons:

- **SegFormer-B0.** One output logit, upsampled 4x to 512 px inside the network, so the exported model returns full-size logits.
  The ADE20K checkpoint is used instead of `mit-b0` because its decoder is trained too; only the last 1x1 layer starts from scratch.
  Loss: binary cross-entropy plus soft Dice on valid pixels (panels are about 1% of all pixels). AdamW, 1e-4 for the encoder and 1e-3
  for the decoder, weight decay 0.01, warm-up of at most 500 steps, cosine to 1%, gradient clipping at 1.0, mixed precision.
  Augmentation: 90 degree rotations, flips, mild brightness, contrast, saturation. `--jitter 0.7` adds random zoom and shift to 70% of the
  images; section 4 (off-centre test) explains why.
  Best epoch: highest val pixel IoU at probability 0.5.
- **YOLO26n-seg.** Ultralytics trainer, cosine schedule, `optimizer=auto` (MuSGD at 0.01 for runs over 10,000 steps, AdamW for shorter ones),
  random scale (0.9 to 1.1) and translation (at most 10%, 51 px), both flips, mild colour jitter, mosaic with probability 0.5 and off for the last eighth of the run.
  With `--jitter` the built-in scale and translation are off.
  Best epoch: Ultralytics fitness (box plus mask mAP) on val.
- **NMS-free head.** YOLO26 has two heads. Ultralytics 8.4.255 validates and exports the one-to-many head with NMS by default. `nms=False` in
  training, prediction and export selects the one-to-one head, so the epochs are selected with, and the scores belong to, the network that
  runs in the browser without a suppression step.
- **Seeds** are fixed (0). SegFormer uses deterministic cuDNN kernels; repeated runs on another GPU model will still differ slightly.

Interrupted runs continue from the last finished epoch when the same command is repeated. **Extending** a finished run: repeat the command with more
`--epochs`. Weights and optimizer state carry on, and the cosine is evaluated for the new length, so the
learning rate first jumps up to where a run of that length would be. The result is a warm restart, not identical to one long run.

## 4. After training

```bash
RUN=segformer_b0_jit ARM=segformer_b0_jit LABEL="40 epochs, jitter 0.7" SKIP=torch bash scripts/finish_baseline.sh segformer
RUN=yolo26n_seg_jit ARM=yolo26n_seg_jit LABEL="100 epochs, jitter 0.7" SKIP=torch bash scripts/finish_baseline.sh yolo
python scripts/compare.py --split test
```

It exports, quantizes, predicts and scores. `SKIP=torch` leaves out
the same predictions with PyTorch, which take hours on a CPU and gave the same test scores for the short YOLO run.

What it runs, step by step:

| step | script | note |
|---|---|---|
| predict | `predict_torch.py`, `predict_onnx.py` | val first: the score threshold with the best val pixel F1 is stored in `arm.json` and used for test |
| export | `export_onnx.py` | opset 17, fixed 1x3x512x512; compares masks with PyTorch on 12 val images |
| quantize | `quantize_onnx.py` | see below |
| score | `evaluate.py`, `compare.py` | see README, Scoring |

**Off-centre test.** `predict_*.py --shift` and `evaluate_shift.py` score the BDAPPV test tiles again after moving image and mask by 96 px (mirrored
borders), with the same thresholds. `compare.py` shows the result next to the ordinary IoU. `--shift flat` leaves the border black instead.

BDAPPV photos are centred on the annotated installation, and a model can learn that. Two YOLO26n-seg runs without jitter, 32 epochs each, same
data and seed, show it on the test photos (fp32 ONNX, IoU):

| run | Google: centred | moved 96 px, mirrored border | moved 96 px, black border | IGN: centred | mirrored | black |
|---|---|---|---|---|---|---|
| `yolo26n_seg_stock`: stock Ultralytics augmentation (`--stock`) | 0.868 | **0.628** | 0.880 | 0.722 | 0.706 | 0.746 |
| `yolo26n_seg_ft`: my first settings | 0.834 | **0.287** | 0.877 | 0.725 | 0.692 | 0.747 |
| `yolo26n_seg_jit`: jitter 0.7, 100 epochs | 0.878 | 0.876 | 0.880 | 0.731 | 0.736 | 0.747 |

My first settings were milder than the stock ones, to keep the ground resolution: `scale` 0.1 (stock 0.5), `mosaic` 0.5 (1.0), `flipud` 0.5 (0),
`hsv` 0.01 / 0.3 / 0.2 (0.015 / 0.7 / 0.4), `close_mosaic` at one eighth of the epochs (10), cosine schedule. They made the problem much worse: the
stock settings lose 0.24 IoU on moved Google photos, mine lost 0.55. The runs differ in several settings at once, so which one matters is not known.
One seed per run. The stock run was made with Ultralytics 8.4.255 and passes no augmentation argument at all; of its other arguments only `imgsz`
512, `batch` 64, `epochs` 32, `patience` 0 and `nms=False` are not default.

The mirroring is not the reason, as a check on 60 Google photos shows (`scripts/check_centre_bias.py`, threshold 0.25, IoU and photos with a hit):

| input | stock | my first settings |
|---|---|---|
| original | 0.893, 60 | 0.900, 60 |
| moved by 96 px, mirrored border | 0.582, 38 | 0.175, 10 |
| moved by 96 px, black border | 0.892, 60 | 0.904, 60 |
| moved by 96 px, grey border | 0.893, 60 | 0.904, 60 |
| centred, mirrored ring around it | 0.879, 60 | 0.896, 60 |
| 320 px crop from the centre, enlarged | 0.872, 59 | 0.790, 57 |
| 320 px crop from the corner, enlarged | 0.345, 22 | 0.041, 3 |

Both models find the panel when the frame of the photo is visible and lose it when the frame is hidden. Ultralytics' own shift and mosaic fill the
border with grey, which keeps the frame visible: with the stock strength they reduce the problem and do not remove it. For this reason the main
baseline runs use `--jitter 0.7`: a random zoom (0.75 to 1.33) and shift (up to 160 px) with mirrored borders, the same transform for SegFormer
(`solar/baselines/data.py`) and YOLO (`solar/baselines/yolo_jitter.py`, which also labels the mirrored panels). For YOLO it replaces the built-in
shift and scale. The jitter run is also three times longer, so it is not a pure comparison of augmentations.

```bash
A=yolo26n_seg_stock_onnx_fp32; F=$SOLAR_WORK/weights/yolo26n_seg_stock_fp32.onnx
python scripts/train_yolo.py --out "$SOLAR_WORK/runs/yolo26n_seg_stock" --layout "$SOLAR_WORK/yolo_layout_stock" --epochs 32 --batch 64 --workers 8 --stock
python scripts/export_onnx.py --kind yolo --weights "$SOLAR_WORK/runs/yolo26n_seg_stock/weights/best.pt" --out $F
for s in val test; do python scripts/predict_onnx.py --arm $A --kind yolo --weights $F --split $s; done
python scripts/evaluate.py --arm $A --split val --select-presence
for f in mirror flat; do
  python scripts/predict_onnx.py --arm $A --kind yolo --weights $F --split test --shift $f
  python scripts/evaluate_shift.py --arm $A --split test --fill $f
done
python scripts/check_centre_bias.py --weights $F
```

**Unlabelled panels.** BDAPPV, mainly its Google photos, contains panels without a label, both on roofs next to the annotated installation and in
photos whose mask is empty. Every model that finds them is charged false positives. BDAPPV precision is therefore underestimated for every model, and
the share of negative photos on which a model fires (`presence_fpr`) is overestimated.

`scripts/review_false_positives.py --arm ARM` makes a contact sheet of the largest false-positive areas. For SegFormer-B0 trained with jitter I looked
at the 40 largest of 372 on the BDAPPV test photos (38 Google, 2 IGN; 54% of all false-positive pixels):

| judged by eye | areas | pixels |
|---|---|---|
| look like real, unlabelled panels | about 24 | 110,191 |
| clearly not panels (metal and white roofs, glazing) | about 11 | 99,359 |
| cannot tell | 5 | 16,665 |

This is a manual visual estimate, not ground truth, and it covers only the largest areas of one model. One uncertain dark roof counted as panels holds
36,919 px; without it the first row is 73,272 px, less than the clear errors. The test labels were left as they are: correcting them from the predictions
of one model would favour that model in the comparison.

**Int8 rule.** Four variants are made, from most to least quantized: static int8 of the whole graph, static without the nodes after the last
convolution, static for Conv/MatMul only, dynamic. Calibration uses 128 train images. They are scored in this order on 600 val images each at its own best threshold;
the first one within 0.02 pixel F1 of fp32 is taken, or the best if none is. Later variants are then not scored (`--all-variants` scores them too).
Scoring takes most of the time: about 0.05 to 0.3 s per image and model. A barely trained YOLO is at the slow end, because it returns many uncertain masks that all have to be decoded.
Static int8 of the complete YOLO graph scores **0.0**: box coordinates (up to 512) and scores (0 to 1) are concatenated into one tensor, and a single
int8 scale rounds the scores to zero. Leaving out the nodes after the last convolution fixes it.

**7-bit weights.** Static quantization uses `reduce_range=True`. With full 8-bit weights the same YOLO file gave very different masks on x86 CPUs
without VNNI instructions (overall mask IoU 0.14 between a laptop with VNNI and a mixed set of cloud CPUs, 100 val images), because sums of 8-bit products
overflow 16 bits there. With 7-bit weights the masks were identical on the laptop and on cloud CPUs without VNNI. fp32 was identical everywhere.

## 5. Speed

On an idle machine; both scripts refuse to start while more than 8% of the CPU is in use (`--allow-load` marks the result unreliable).

```bash
python scripts/bench_cpu.py --arm segformer_b0_jit_onnx_int8
mkdir -p "$SOLAR_WORK/web_ort" && (cd "$SOLAR_WORK/web_ort" && npm pack onnxruntime-web@1.31.1 && tar xf onnxruntime-web-*.tgz)
python scripts/bench_browser.py --tiles 40 --arm segformer_b0_jit_onnx_int8
```

The README lists what the browser benchmark needs (Node.js, `libatomic1`, Chromium).

The browser benchmark runs onnxruntime-web (WASM, 1 and 4 threads) in headless Chromium and compares its masks with the native ones.

Median ms per 512 x 512 tile, from RGB array to mask (file decoding not included):

| arm | native, 1 thread | native, 4 threads | native, 12 threads | browser, 1 thread | browser, 4 threads |
|---|---|---|---|---|---|
| `segformer_b0_jit` fp32 | 222.6 | 113.1 | 125.9 | 517.1 | 210.9 |
| `segformer_b0_jit` int8 | 148.1 | 81.1 | 88.1 | 481.5 | 191.4 |
| `yolo26n_seg_jit` fp32 | 58.2 | 33.2 | 63.2 | 174.3 | 77.7 |
| `yolo26n_seg_jit` int8 | 28.3 | 18.8 | 53.8 | 124.3 | 58.4 |

Intel Core i5-13420H laptop on mains power (8 cores, 12 threads, seen through WSL2 on Windows, balanced power plan), Python 3.11.18,
onnxruntime 1.32.0, onnxruntime-web 1.31.1, headless Chromium 161.0.8219.4. 100 test tiles natively, 40 in the browser, one warm-up run first.
The short runs have the same networks and differ by at most 9% (12 threads) or 4% (all other columns measured for them).
This CPU mixes fast and slow cores: with all 12 threads every model is slower than with 4, and YOLO is slower than with one.
The 4-thread native column was measured separately (`bench_cpu.py --worker 4`) and is not in the comparison table.

Browser masks: identical to the native ones for fp32 and for YOLO int8. SegFormer int8 differs in about 700 pixels over 40 tiles (IoU between the two 0.995),
and their F1 differs by at most 0.0003.

## 6. Dead ends

- Augmentation took 47 ms per image and would have starved the GPU; one combined colour matrix instead of separate steps brought loading plus
  augmentation to 20 ms.
- Exporting YOLO with default settings gives the other head, which needs NMS in the browser.
