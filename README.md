# Solar panel segmentation: Mirage against SegFormer-B0 and YOLO26n-seg

Can [Mirage](https://huggingface.co/Cactus-Compute/mirage), a small general vision model that runs on a CPU and in a browser, be specialised for finding
rooftop solar panels in aerial photos? And is it then worth using instead of a small model made for segmentation?

I fine-tuned Mirage, SegFormer-B0 and YOLO26n-seg on the same 39,546 images, scored them with the same code on 7,789 held-out images,
and timed them on the same laptop. This repository has everything needed to repeat that: the dataset build, the three training recipes, export and
quantization, the scoring, and the CPU and browser benchmarks. The public documentation on fine-tuning Mirage for detection is thin, so
that part is described step by step, with what did not work.

**Short answer.** Fine-tuning takes Mirage from unusable (IoU 0.07) to useful (IoU 0.76), but the two dedicated models are more accurate (0.83)
and faster on this laptop: 12 to 93 times on one CPU thread, 1.8 to 7 times on one browser thread. The gap in accuracy is largest on the Californian images.
Fewer labels do not help Mirage: with 100, 500 and 2,500 training images SegFormer-B0 leads, and Mirage is ahead of YOLO26n-seg only with 100, narrowly. One Mirage file can keep
most of its general abilities next to the panels, but then its panel IoU drops to 0.635. What remains in its favour is the [licence](#licences).

![Flow diagram: from the two data sources through the dataset build, the split, three training paths, the deployable files, prediction and timing, to the comparison](docs/figures/flow_diagram.png)

A one-page summary is in [docs/figures/poster.pdf](docs/figures/poster.pdf) ([PNG](docs/figures/poster.png)). The Ultralytics and Cactus Compute logos in it
belong to their owners and only name the tools compared.

## Results

Test split, 7,789 tiles of 512 x 512 px that no model saw in training or model selection.

| model | IoU (95% interval) | Google | IGN | Bradbury | moved 96 px, Google / IGN | GeoTIFFs, IoU | instance F1 | MB | CPU ms, 1 / 12 threads | browser ms, 1 / 4 threads |
|---|---|---|---|---|---|---|---|---|---|---|
| **YOLO26n-seg**, fp32 | 0.833 (0.820-0.846) | 0.878 | 0.731 | 0.692 | 0.876 / 0.736 | 0.582 | 0.846 | 11.1 | 58 / 63 | 174 / 78 |
| **YOLO26n-seg**, int8 | 0.831 (0.817-0.843) | 0.874 | 0.731 | 0.697 | 0.867 / 0.737 | 0.535 | 0.829 | 3.5 | 28 / 54 | 124 / 58 |
| **SegFormer-B0**, fp32 | 0.829 (0.813-0.844) | 0.866 | 0.743 | 0.706 | 0.874 / 0.748 | 0.555 | 0.827 | 15.0 | 223 / 126 | 517 / 211 |
| **SegFormer-B0**, int8 | 0.832 (0.817-0.846) | 0.871 | 0.743 | 0.700 | 0.873 / 0.741 | 0.569 | 0.825 | 4.6 | 148 / 88 | 482 / 191 |
| **Mirage**, fine-tuned | 0.763 (0.743-0.780) | 0.832 | 0.674 | 0.430 | 0.772 / 0.654 | 0.285 | 0.772 | 21.6 | 2640 / 688 | 911 / - |
| Mirage, fine-tuned, detector only (GPU) ¹ | 0.768 (0.749-0.785) | 0.836 | 0.674 | 0.450 | 0.773 / 0.652 | 0.289 | 0.774 | 32.4 | - | - |
| Mirage, as published | 0.071 (0.056-0.089) | 0.084 | 0.062 | 0.004 | 0.058 / 0.041 | 0.000 | 0.034 | 21.6 | - | - |
| SegFormer-B0, short run ², fp32 | 0.838 (0.822-0.853) | 0.878 | 0.748 | 0.702 | 0.869 / 0.726 | 0.564 | 0.829 | 15.0 | 223 / 125 | 517 / 212 |
| SegFormer-B0, short run ², int8 | 0.837 (0.821-0.852) | 0.878 | 0.743 | 0.699 | 0.867 / 0.725 | 0.582 | 0.827 | 4.6 | 146 / 90 | 488 / 199 |
| YOLO26n-seg, short run ², fp32 | 0.798 (0.764-0.826) | 0.834 | 0.725 | 0.666 | 0.287 / 0.692 | 0.421 | 0.840 | 11.1 | 57 / 61 | 175 / 78 |
| YOLO26n-seg, short run ², int8 | 0.809 (0.780-0.832) | 0.848 | 0.727 | 0.675 | 0.215 / 0.691 | 0.459 | 0.827 | 3.5 | 29 / 49 | 125 / 59 |

- **IoU** is pooled over all pixels; the interval is a 95% bootstrap over images. Google and IGN are the two photo providers of BDAPPV (France, Belgium),
  Bradbury is California.
- **Moved 96 px**: the BDAPPV tiles shifted by 96 px, scored for Google / IGN. The photos are centred on the installation, so a model can score well by looking in the
  middle. Compare with the Google and IGN columns.
- **GeoTIFFs**: 12 complete Bradbury images, where 85% of the tiles have no panel. This is the closest to real use.
  For SegFormer-B0 and YOLO26n-seg almost the whole drop against the Bradbury tiles comes from false panels on a few empty tiles: [breakdown](docs/results.md#complete-geotiffs-where-the-errors-are).
  Training YOLO26n-seg on mined hard negatives halves those false panels but costs recall: [hard negatives](docs/results.md#hard-negatives-for-yolo26n-seg).
- **ms per tile**: median on an idle Intel Core i5-13420H laptop, from pixels to mask. CPU with 1 thread and with all 12; browser (WebAssembly in headless
  Chromium) with 1 and with 4 threads. The Mirage browser engine has one thread only.

¹ The fine-tuned encoder, detector and mask head in JAX on a GPU: no text decoder and no CPU engine, so it has no laptop or browser time. It shows how little is lost
in the model file and engine (0.763 against 0.768). ² 22 epochs (SegFormer-B0) and 32 epochs (YOLO26n-seg) without jitter; the main runs have 40 and 100 epochs with it.

What I take from it:

- The two dedicated models are level: the 95% interval of the IoU difference between them (trained with jitter, fp32) is -0.016 to +0.006 (SegFormer-B0 minus YOLO26n-seg).
- 8-bit quantization costs them little: at most 0.002 IoU for SegFormer-B0 and for the main YOLO26n-seg run, for files less than a third of the size. YOLO26n-seg int8 loses
  0.017 instance F1 and, on the complete GeoTIFFs, 0.047 IoU.
- Mirage is 0.05 to 0.09 IoU behind SegFormer-B0 (95% interval, main fp32 run). It is weakest on Bradbury and on complete images, with a false panel in 14% of the empty tiles.
- **Licence is the one clear advantage of Mirage here.** Mirage and its engine are Apache 2.0. YOLO26 is AGPL-3.0, and the pretrained SegFormer-B0 weights are
  under NVIDIA's non-commercial licence, which also covers models fine-tuned from them. For a closed commercial product, Mirage is the only one of the three whose model licence
  allows it without buying a licence or retraining from other weights. The terms of the training photos apply to all three. See [Licences](#licences).
- **Few labels are no advantage for Mirage.** SegFormer-B0 is better at every size I tried ([below](#with-few-labelled-images)).
- **Several tasks in one file cost accuracy.** Training on panels alone erases Mirage's general abilities; training that keeps them costs 0.09 to 0.17 IoU on panels ([below](#one-file-for-several-tasks)).
- **YOLO26n-seg without jitter learned the photo centre.** Moving the Google photos by 96 px dropped it from 0.868 to 0.628 with the stock Ultralytics
  settings, and from 0.834 to 0.287 with the milder zoom and mosaic I first used. Random zoom and shift with mirrored borders ("jitter") during training
  fixes this (0.878 to 0.876). SegFormer-B0 hardly had the problem.

![Six IGN test photos with ground truth and the masks of the three models](docs/figures/examples_ign.png)

*Six IGN photos from the test split, drawn at random with seed 0 and not picked by eye: four with panels, then one on which Mirage fails (IoU below 0.1, which happens
on 7% of the IGN test photos with panels; the first tile is another such case), then one without panels. Green: ground truth. Red: predictions of YOLO26n-seg fp32, SegFormer-B0 fp32 and fine-tuned Mirage. Six tiles
do not represent the scores in the table. Made by `scripts/make_examples_figure.py`. Photos: © IGN, through the BDAPPV dataset,
[Etalab Open Licence 2.0](https://www.etalab.gouv.fr/wp-content/uploads/2018/11/open-licence.pdf), scaled and overlaid with masks.*

All columns, paired differences and the off-centre controls are in [docs/results.md](docs/results.md).

### With few labelled images

The same three models trained on 100, 500 and 2,500 images, each set inside the next. Mirage is the detector on a GPU (JAX), like `mirage_ft_jax` above.
Each cell: **IoU** (95% interval), then IoU on the complete GeoTIFFs / instance F1.

| training images | SegFormer-B0 | YOLO26n-seg | Mirage |
|---|---|---|---|
| 100 | **0.622** (0.591-0.652)<br>0.317 / 0.648 | **0.525** (0.499-0.548)<br>0.215 / 0.429 | **0.552** (0.523-0.577)<br>0.143 / 0.602 |
| 500 | **0.739** (0.708-0.762)<br>0.397 / 0.728 | **0.679** (0.655-0.700)<br>0.239 / 0.696 | **0.661** (0.630-0.685)<br>0.198 / 0.720 |
| 2,500 | **0.783** (0.767-0.799)<br>0.416 / 0.740 | **0.728** (0.707-0.746)<br>0.282 / 0.759 | **0.721** (0.699-0.743)<br>0.247 / 0.733 |
| 39,546 | **0.829** (0.813-0.844)<br>0.555 / 0.827 | **0.833** (0.820-0.846)<br>0.582 / 0.846 | **0.768** (0.749-0.785)<br>0.289 / 0.774 |

- **SegFormer-B0 has the best IoU at every small size**, and the interval of its difference to the other two excludes 0 each time. (By instance F1, YOLO26n-seg is ahead with 2,500.) With all images it is level with YOLO26n-seg.
- **Mirage is ahead of YOLO26n-seg only with 100 images, and narrowly**: by 0.009 to 0.045 IoU, with no clear difference in the mean of the three sources. With 500 and 2,500 images there is no clear difference in pooled IoU; with 500, YOLO26n-seg is ahead in the mean of the sources. In the CPU engine
  Mirage reaches 0.730 with 2,500 images.
- **The official `cactus mirage finetune` does not work for this with few labels**: IoU 0.015 with 100 images and 0.000 with 500, on 600 val tiles. Training the detector as described here gives 0.430 there with 100 images.
- **Read with care.** One subset and one seed per size. The score cut-offs were chosen on all 7,855 val images, which nobody with 100 labels has. The number of steps was fixed beforehand and is the same for the three small sizes
  (SegFormer-B0 3,120, YOLO26n-seg 3,925, Mirage 4,000 with the encoder moving from step 860); the full-data runs trained longer (49,400, 61,800 and 14,000).

Per source and with paired differences: [docs/results.md](docs/results.md#few-labelled-images). Commands: [docs/extra_experiments.md](docs/extra_experiments.md).

### One file for several tasks

The published Mirage describes scenes and finds many kinds of objects. Does it still do so after learning panels? Tested with 500 ordinary photos of COCO val2017 (3,645 labelled objects).

| | published | fine-tuned on panels | joint run |
|---|---|---|---|
| photos with a detection | 99.4% | 34.4% | 97.4% |
| detections per photo | 10.1 | 0.8 | 15.0 |
| objects found with the right name (recall) | 0.205 | 0.000 | 0.199 |
| detections with a COCO name that are right (precision) | 0.332 | 0 | 0.176 |
| panels: val IoU | 0.061 | 0.706 | 0.626 |
| panels: test IoU (95% interval) | 0.071 (0.056-0.089) | 0.763 (0.743-0.780) | 0.635 (0.592-0.675) |

- **Joint run**: trained from the published weights on panels and, in every step, on as many ordinary photos (4,000 COCO images without their labels), where the model has to give the same outputs as the published one. The decoder also
  learned from the published model's own descriptions.
- **Training on panels alone erases the general abilities.** That file answers every photo with a sentence about panels and reports some in a third of them.
- **The joint run keeps them, at a price**: 0.085 to 0.174 IoU on panels (95% interval), and it repeats objects, which halves the precision.
- **Not shown**: whether Mirage can learn a second *new* task next to panels, as I had no second labelled one. It is one run without tuning, with 10,000 steps against 14,000 for the panel-only file, so the loss is not all due to sharing.

Details and example answers: [docs/results.md](docs/results.md#one-file-for-several-tasks) and the [Mirage notes](docs/mirage_finetuning_notes.md#one-file-several-tasks-results).

### Against published results

Same images as the publications: test photos with panels, at their original 400 px, mean IoU over batches of 8.

| model | Google IoU | IGN IoU |
|---|---|---|
| DeepLabV3-ResNet101, [published](https://huggingface.co/gabrielkasmi/bdappv-models) | 0.884 | 0.735 |
| SegFormer-B0 at 416 px, published (same page) | - | 0.736 |
| **YOLO26n-seg**, fp32 | 0.886 | 0.745 |
| **SegFormer-B0**, fp32 | 0.884 | 0.752 |
| **Mirage**, fine-tuned | 0.845 | 0.687 |
| Mirage, fine-tuned, detector only (GPU) | 0.847 | 0.685 |
| Mirage, as published | 0.060 | 0.059 |

The published models were each trained on one provider, mine on both and on Bradbury. For Bradbury the nearest published figure is
[SolarMapper](https://arxiv.org/abs/1902.10895v1) with IoU 0.67, but on a different split, so it is only an orientation.

## Setup

Linux (or WSL2) with `git`, `curl` and conda. Training needs an NVIDIA GPU; prediction, scoring and the benchmarks run on a CPU. Disk: 53 GB for the sources and about
35 GB for the dataset and runs.

Two environments, because the CUDA libraries of PyTorch replace files that JAX loads from the same place:

```bash
conda create -n solar_mirage python=3.11 -y       # dataset, Mirage, scoring, tests
conda activate solar_mirage
pip install -r requirements_mirage.txt

conda create -n solar_baselines python=3.11 -y    # SegFormer-B0, YOLO26n-seg, ONNX, benchmarks
conda activate solar_baselines
pip install -r requirements_baselines.txt
pip install --no-deps ultralytics==8.4.255 ultralytics-thop==2.2.7
```

| | main libraries |
|---|---|
| `solar_mirage` | cactus-compute 4.4.1, JAX 0.10.2, Flax, Optax, OpenCV, pandas |
| `solar_baselines` | PyTorch 2.16.0, Transformers 5.27.1, Ultralytics 8.4.255, ONNX Runtime 1.32.0 |

Settings: copy the example, enter your work folder (dataset, checkpoints, results) as `SOLAR_WORK`, and load the file **in every new shell**. The commands below use
`$SOLAR_WORK` directly, and the scripts stop with a message if it is not set.

```bash
cp local.env.example local.env        # then edit it
set -a; . ./local.env; set +a
echo "$SOLAR_WORK"                    # must print your folder
```

`SOLAR_RAW` in the same file says where the downloads `BDAPPV/` and `Bradbury/` are kept; without it they go into the repository folder. The extra requirements of the browser benchmark
are listed under [Speed](#speed).

## Data

| | content | size | source |
|---|---|---|---|
| BDAPPV | 45,733 rooftop photos, 400 px, Google and IGN, France and Belgium | 8 GB | [Hugging Face](https://huggingface.co/datasets/gabrielkasmi/bdappv), [paper](https://doi.org/10.1038/s41597-023-01951-4) |
| Bradbury | 601 aerial GeoTIFFs, 0.3 m, four Californian cities, with panel polygons | 45 GB | [figshare](https://doi.org/10.6084/m9.figshare.3385780.v4) |

```bash
conda activate solar_mirage
python scripts/download_data.py       # both, into $SOLAR_RAW (default: this folder); repeat the command to continue
python scripts/build_solar512.py      # $SOLAR_WORK/solar512; about 15 to 20 minutes on the laptop
python -m pytest tests                # checks the build as well
```

### Trying the pipeline on a small sample

`--sample` builds a dataset of 617 tiles (480 photos and 3 GeoTIFFs) in about 8 minutes. It still **needs the complete download**, because the splits are computed from all files.

```bash
python scripts/build_solar512.py --sample --out "$SOLAR_WORK/sample/solar512"
export SOLAR_WORK=$SOLAR_WORK/sample       # in this shell only: everything below now uses the sample
```

| runs on the sample | needs the full dataset |
|---|---|
| training SegFormer-B0 and YOLO26n-seg (use `--epochs 1 --batch 4`) | every number in this README |
| `finish_baseline.sh`: export, quantization, predictions, scores, off-centre test | `evaluate_published.py`: the published protocols use all official test photos; it says so and writes nothing |
| the whole Mirage chain with small settings: `bash scripts/mirage_quick.sh` | `make_fewlabel_splits.py`, which draws up to 2,500 training images |
| `compare.py --arms a,b,c`; the speed benchmarks (with `--tiles 10`) | |

The scores on the sample mean nothing; it only shows that the steps run. After a quick or `LIMIT` run the arms are scored on different numbers of images, so give
`compare.py` the arms to put side by side with `--arms`; without it, it stops and says that the arms were scored on different images. With the full dataset, `LIMIT=100` in front of `finish_baseline.sh` gives a similar quick test of a trained model.

The build turns both sources into 512 px tiles with one mask each. What it does to the data, and why:

- **Splits.** BDAPPV keeps its official split by French department. Bradbury is split 70/15/15 by whole GeoTIFF, stratified by city. Bradbury tiles are half with and half without panels.
- **One photo, several masks.** Some BDAPPV photos occur byte-identical under several ids (256 groups), and in 20 groups the masks differ: each marks other panels. Every copy
  gets the union of the masks. This changed 34 samples. If identical photos were in different splits, all go to test.
- **Exclusions**, for every model and split: 4,214 photos without a mask although the same installation has one from the other provider or in another copy
  (`suspect_negative`; some visibly show panels), and 271 blank or "no imagery" placeholders. Together 4,377.

| images used | train | val | test |
|---|---|---|---|
| BDAPPV Google | 19,267 | 3,421 | 3,569 |
| BDAPPV IGN | 10,009 | 2,802 | 2,288 |
| Bradbury | 10,270 | 1,632 | 1,932 |
| total | 39,546 | 7,855 | 7,789 |

902 further tiles complete the 12 GeoTIFFs. File layout, column meanings and tiling code: [docs/dataset.md](docs/dataset.md).

## Training

Times are for the laptop used here (RTX 3050 with 6 GB, i5-13420H) unless stated. The long runs of the benchmark were made on a rented L40S with the same scripts;
[docs/modal.md](docs/modal.md) describes that option. **Laptop times marked "estimate" were never run in full.**

| step | laptop | rented L40S, measured |
|---|---|---|
| dataset build | 15 to 20 min, measured | |
| Mirage, head only: 4,000 steps, batch 8 | 18 min, measured | |
| Mirage, encoder run: 14,000 steps, batch 16 in 4 parts | about 4 h, estimate from 0.5 s per 8 images | under 40 min |
| Mirage, text decoder (LoRA): 3 epochs | 12 min, measured | |
| SegFormer-B0, 40 epochs | about 14 h, estimate: 34 images/s at batch 16, measured on 1,600 images | 96 min |
| YOLO26n-seg, 100 epochs | about 2 days, estimate: 21 images/s at batch 4, measured on 800 images; larger batches not timed | 134 min |
| Mirage predictions: val, test, moved test, complete GeoTIFFs | 3 to 5 h with 5 processes, estimate from 2.64 s per tile and thread | |
| ONNX predictions of the same splits | under 1 h per model, estimate from the time per tile | |
| 8-bit quantization | 8 to 20 min, measured | |

For a first try, `--epochs` can be much smaller: the short SegFormer-B0 run (22 epochs) scored as well as the long one on the test split.

### Mirage

The official fine-tuning trains only the text decoder and leaves the detector frozen. The frozen detector proposes a matching box for only 19% of the panels, and this route returned
no boxes at all in my test. So the detector and mask head are trained first, then the decoder, then both are merged:

```bash
conda activate solar_mirage
export CACTUS_TELEMETRY=0
RUNS=$SOLAR_WORK/mirage/runs; LORA=$SOLAR_WORK/mirage/lora

# 1. Published weights, checked by SHA-256
python scripts/mirage_fetch.py
python scripts/mirage_export_map.py                      # self-test: can trained values be written back into the model file?

# 2. Detector, mask head and, after 3,000 steps, the encoder
python scripts/mirage_train_dense.py --name mirage_enc --rows 0 --steps 14000 --batch 16 --accumulate 4 --lr 1e-3 \
    --scope encoder --encoder-delay 3000 --encoder-lr 3e-5 --jitter 0.7      # add --resume to continue after a stop
python scripts/mirage_check_export.py "$RUNS/mirage_enc" 50                 # does the engine reproduce the training model?

# 3. Text decoder: teach it to list every detection
python scripts/mirage_make_jsonl.py --out "$LORA/data"
python scripts/mirage_lora.py --name mirage_lora --name-all --data "$LORA/data" --perception "$RUNS/mirage_enc"
```

The result is `$LORA/mirage_lora/mirage.cact`, one file of 21.6 MB for the CPU and browser engines. `--accumulate 4` splits each batch to fit 6 GB; leave it out on a larger GPU.
To see what training the head alone gives: `--scope head --rows 6000 --steps 4000 --batch 8`, about 18 minutes.

**Quick try-out.** `bash scripts/mirage_quick.sh` runs the whole Mirage chain (training, export check, LoRA, prediction, cut-off, scoring) with small settings on the
[small sample](#trying-the-pipeline-on-a-small-sample), in about 30 minutes on my laptop while other jobs were running. The result is `$SOLAR_WORK/results/quick__test.json`.
It predicts 48 val and 48 test tiles. It shows that every step works on your machine; the scores mean nothing. By hand, the same is done with `--limit N`: give the same N to
`mirage_predict.py`, `mirage_predict_jax.py`, `mirage_cutoff.py sweep` and `record`, and `evaluate.py`, and they all use the same fixed subset. The small dataset does not hold
the 900 val tiles that I used to compare runs, so the scripts warn and take some of its own val tiles.

The reasons for each setting, the engine's undocumented behaviour, the location of every weight in the model file and the failed attempts are in
[docs/mirage_finetuning_notes.md](docs/mirage_finetuning_notes.md).

Training on a few images only, and the joint run that keeps the general abilities: [docs/extra_experiments.md](docs/extra_experiments.md).

### SegFormer-B0

```bash
conda activate solar_baselines
python scripts/train_segformer.py --out "$SOLAR_WORK/runs/segformer_b0_jit" --epochs 40 --batch 32 --jitter 0.7 --workers 8
```

Starts from NVIDIA's ADE20K checkpoint with one output class. Binary cross-entropy plus Dice loss, AdamW, best epoch by val IoU.

### YOLO26n-seg

```bash
python scripts/train_yolo.py --out "$SOLAR_WORK/runs/yolo26n_seg_jit" --layout "$SOLAR_WORK/yolo_layout" \
    --epochs 100 --batch 64 --jitter 0.7 --workers 8
```

Starts from the COCO checkpoint, with the Ultralytics trainer and the head that needs no non-maximum suppression. The jitter replaces Ultralytics' own shift and scale, which leave a
grey frame that gives the photo centre away.

These batch sizes need about 10 GB of GPU memory. With 6 GB, `--batch 16` fits for SegFormer-B0 (just, about 5 GB); for YOLO26n-seg start with
`--batch 16`, as only batch 4 was tried. The effect on the scores was not measured. Repeating a command continues an interrupted run. Settings, reasons and dead ends: [docs/baselines_notes.md](docs/baselines_notes.md).

## Prediction and scoring

Every model writes the same prediction files, and one harness scores them against the same masks. Thresholds are chosen on val and then fixed. `test` is never used for a choice.

SegFormer-B0 and YOLO26n-seg: one script exports to ONNX, makes the 8-bit version, predicts and scores.

```bash
conda activate solar_baselines
RUN=segformer_b0_jit ARM=segformer_b0_jit LABEL="40 epochs, jitter 0.7"  SKIP=torch bash scripts/finish_baseline.sh segformer
RUN=yolo26n_seg_jit  ARM=yolo26n_seg_jit  LABEL="100 epochs, jitter 0.7" SKIP=torch bash scripts/finish_baseline.sh yolo
```

Mirage: the engine is slow, so val is predicted once with every detection, and the cut-off is chosen on the saved scores. All steps continue where they stopped.

```bash
conda activate solar_mirage
W=$SOLAR_WORK/mirage/lora/mirage_lora/mirage.cact; P=$SOLAR_WORK/preds; N=5      # N processes with one thread each
for i in $(seq 0 $((N-1))); do
  python scripts/mirage_predict.py --arm mirage_ft_raw --split val --weights "$W" --rule all --min-score 0 --threads 1 --shard $i/$N &
done; wait
python scripts/mirage_cutoff.py sweep "$P/mirage_ft_raw"                          # prints the best cut-off; mine was 0.40
python scripts/mirage_cutoff.py apply "$P/mirage_ft_raw" "$P/mirage_ft" 0.40 val
bash scripts/mirage_predict_arm.sh mirage_ft "$W" $N --rule all --min-score 0.40  # test, complete GeoTIFFs, scores
for i in $(seq 0 $((N-1))); do
  python scripts/mirage_predict.py --arm mirage_ft --split test --shift --weights "$W" --rule all --min-score 0.40 --threads 1 --shard $i/$N &
done; wait
python scripts/evaluate_shift.py --arm mirage_ft --split test                     # off-centre test
```

The fine-tuned detector alone, on a GPU and without the engine (`mirage_ft_jax` in the table):

```bash
RUNS=$SOLAR_WORK/mirage/runs
for s in val test test_full; do python scripts/mirage_predict_jax.py --run "$RUNS/mirage_enc" --arm mirage_ft_jax --split $s --min-score 0.4; done
python scripts/mirage_predict_jax.py --run "$RUNS/mirage_enc" --arm mirage_ft_jax --split test --shift --min-score 0.4
python scripts/evaluate.py --arm mirage_ft_jax --split val --select-presence
python scripts/evaluate.py --arm mirage_ft_jax --split test
python scripts/evaluate_shift.py --arm mirage_ft_jax --split test
```

Compare all scored models, and score them the way the publications do:

```bash
python scripts/compare.py --split test                                            # $SOLAR_WORK/results/comparison__test.md
python scripts/evaluate_published.py --arm segformer_b0_jit_onnx_fp32 --arm yolo26n_seg_jit_onnx_fp32 --arm mirage_ft
python scripts/geotiff_breakdown.py                                               # complete GeoTIFFs: empty tiles against tiles with a panel
```

To segment your own image of any size, split it into tiles and put the masks back together:

```python
import numpy as np
from PIL import Image
from solar.baselines.runtime import make
from solar.tiling import split_image, stitch

image = np.asarray(Image.open("roof.png").convert("RGB"))
predict = make("yolo", "work/weights/yolo26n_seg_jit_int8.onnx", threshold=0.15, threads=4)   # threshold: see preds/<arm>/arm.json
tiles, plan = split_image(image)
mask = stitch(np.stack([predict(t) for t in tiles]), plan)                                    # bool, same height and width
```

The models were trained at about 0.1 to 0.3 m per pixel. Metrics, prediction format and checks: [docs/scoring.md](docs/scoring.md).

## Speed

Run these on an idle machine; they refuse to start when more than 8% of the CPU is in use.

```bash
conda activate solar_baselines
python scripts/bench_cpu.py --arm segformer_b0_jit_onnx_int8 --arm yolo26n_seg_jit_onnx_int8
conda activate solar_mirage
python scripts/bench_cpu.py --arm mirage_ft
```

The browser benchmark needs more:

- **Node.js with npm**, to fetch `onnxruntime-web` (`sudo apt install nodejs npm`, or `conda install -c conda-forge nodejs` without sudo). Node needs the system library `libatomic1` (`sudo apt install libatomic1`, or without sudo
  `export LD_LIBRARY_PATH=$CONDA_PREFIX/lib`, because the conda environment already contains `libatomic.so.1`).
- **Chromium.** `playwright install --with-deps chromium` downloads it and installs its system libraries, which needs sudo. Without sudo, set `CHROMIUM` in `local.env` to a Chrome or
  Chromium that already runs on the machine. `playwright install chromium` alone needs no sudo, but the browser starts only if its libraries (`libnss3`, `libnspr4`, `libasound2` and others) are present.
- **The Mirage browser engine** (`cactus.js`, `cactus.wasm`), which `cactus download wasm` puts into a subfolder `wasm`.

```bash
conda activate solar_baselines
playwright install --with-deps chromium
mkdir -p "$SOLAR_WORK/web_ort" && (cd "$SOLAR_WORK/web_ort" && npm pack onnxruntime-web@1.31.1 && tar xf onnxruntime-web-*.tgz)
python scripts/bench_browser.py --tiles 40 --arm segformer_b0_jit_onnx_int8 --arm yolo26n_seg_jit_onnx_int8

conda activate solar_mirage && pip install playwright==1.66.1        # same version, so it uses the same Chromium
cactus download wasm --model mirage --out "$SOLAR_WORK/mirage/engine"
python scripts/mirage_bench_browser.py --arm mirage_ft --engine "$SOLAR_WORK/mirage/engine/wasm"
```

With 4 threads the native times are 81 ms (SegFormer-B0 int8), 19 ms (YOLO26n-seg int8) and 897 ms (Mirage). This laptop mixes fast and slow cores, so all 12 threads are slower
than 4 for the two ONNX models.

## Limitations

- **Missing labels.** BDAPPV has panels without a label, on neighbouring roofs and in photos with an empty mask. I looked at the 40 largest false positives of SegFormer-B0:
  about 24 seem to be real panels. This is an estimate by eye. Precision on BDAPPV is therefore understated for every model. I left the test labels as they are.
  The complete Bradbury images have the same problem: of the 24 largest false panels of YOLO26n-seg on empty tiles, about 5 look like real panels.
- **Mirage on Bradbury.** IoU 0.43 on tiles and 0.29 on complete images, with a precision of 0.37. Do not use it for counting panels over whole areas.
- **Mirage depends on the machine.** The same weights gave slightly different answers on CPUs with other instruction sets, on AMD instead of Intel, and with another C library.
  Pooled scores moved within their uncertainty. The quantized ONNX models use 7-bit weights because 8-bit ones broke on CPUs without VNNI instructions.
- **One seed.** Each benchmark model is one training run. The short runs (22 and 32 epochs, no jitter) differ from the main runs in length as well as in jitter.
- **Twelve complete images** are few: differences in that column have no interval and should be read with care.
- **Speed** was measured on one laptop. The Mirage file fine-tuned on panels no longer does general image description; see [above](#one-file-for-several-tasks).

## Repository

| | |
|---|---|
| `solar/data`, `solar/tiling.py` | dataset build, tiling and stitching |
| `solar/mirage` | Mirage: detector and mask head in JAX, losses, export, decoding |
| `solar/baselines` | SegFormer-B0 and YOLO26n-seg: training, prediction, ONNX runtime |
| `solar/eval` | sample selection, prediction format, metrics |
| `scripts/` | one command per step; every script has `--help` or a usage text at the top |
| `web/` | browser benchmark page for ONNX models |
| `tests/` | unit tests; `tests/acceptance` checks dataset and scores with a second implementation |
| `modal_*.py`, `solar/mirage_modal` | optional cloud versions of the same steps |
| `docs/` | [results](docs/results.md), [dataset](docs/dataset.md), [scoring](docs/scoring.md), [Mirage notes](docs/mirage_finetuning_notes.md), [few labels and several tasks: commands](docs/extra_experiments.md), [baseline notes](docs/baselines_notes.md), [Modal](docs/modal.md) |

No datasets, weights or prediction files are included; the only photos are those in the example figure.

## Licences

The code in this repository is under the [MIT licence](LICENSE). That covers **this repository's own code only**. The models, libraries and data it uses keep their own
licences, and some do not allow commercial use:

| third party | licence | what it means in practice |
|---|---|---|
| Ultralytics, YOLO26n-seg | AGPL-3.0, or a paid Ultralytics licence | Code that imports `ultralytics` and the YOLO weights you train fall under it: if you distribute them or offer them as a network service, the source must be open under AGPL-3.0. |
| SegFormer-B0 weights | NVIDIA Source Code License | **Non-commercial use only**, including everything derived from them, such as the fine-tuned and quantized weights. |
| Mirage weights, `cactus-compute` | Apache 2.0 (model card and package metadata) | Commercial use and changes allowed; keep the licence and notices. |
| BDAPPV masks and metadata | CC BY 4.0 | Use freely, credit the authors. |
| IGN photos in BDAPPV | Etalab Open Licence 2.0 | Reuse allowed with attribution. The example figure uses only these. |
| Google photos in BDAPPV | Google's terms | Not redistributable. None are included here. |
| COCO, only for the several-tasks experiment | annotations CC BY 4.0; every photo has the licence its Flickr author chose | Do not redistribute the photos without checking each licence. None are included, only download scripts. |
| Bradbury | none stated in the figshare record | Clarify the terms before you redistribute it. No Bradbury data is included, only a download script. |

This is a summary, not legal advice; the licence texts decide.

## Citations

```bibtex
@article{kasmi2023bdappv,
  title   = {A crowdsourced dataset of aerial images with annotated solar photovoltaic arrays and installation metadata},
  author  = {Kasmi, Gabriel and Saint-Drenan, Yves-Marie and Trebosc, David and Jolivet, Rapha{\"e}l and Leloux, Jonathan and Sarr, Babacar and Dubus, Laurent},
  journal = {Scientific Data}, volume = {10}, number = {1}, pages = {59}, year = {2023}, doi = {10.1038/s41597-023-01951-4}
}
@misc{bradbury2018solar,
  title  = {Distributed Solar Photovoltaic Array Location and Extent Data Set for Remote Sensing Object Identification},
  author = {Bradbury, Kyle and Saboo, Raghav and Malof, Jordan and Johnson, Timothy and Devarajan, Arjun and Zhang, Wuming and others},
  year   = {2018}, publisher = {figshare}, doi = {10.6084/m9.figshare.3385780.v4}
}
```
