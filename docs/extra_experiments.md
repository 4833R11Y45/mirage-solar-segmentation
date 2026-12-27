# Two extra experiments: few labels, and one file for several tasks

How to repeat them on your own machine. The results are in [results.md](results.md#few-labelled-images), the reasoning is in the [Mirage notes](mirage_finetuning_notes.md#does-mirage-have-an-edge-elsewhere).
Both need the full dataset, the setup of the [README](../README.md#setup) and the published Mirage weights (`python scripts/mirage_fetch.py`).

I ran the training on a rented L40S and most Mirage engine predictions in cloud containers, with these same scripts and settings; [modal.md](modal.md#the-two-extra-experiments) has those commands.
The command sequences below were put together from those runs. On a laptop with a 6 GB GPU I ran each of them once at reduced length (100 images, 400 steps, one epoch, 40 photos) to check that every command works; the full-length runs were not repeated there.

## Few labelled images

**1. Draw the images.** Three nested lists of 100, 500 and 2,500 training images (seed 0, source and panel shares of the full set), written to `$SOLAR512/splits/`, or `$SOLAR_WORK/solar512/splits/` without that setting:

```bash
conda activate solar_mirage
python scripts/make_fewlabel_splits.py
```

**2. SegFormer-B0 and YOLO26n-seg:** training, export, predictions and scores for all six models, or only for the ones you name.

```bash
conda activate solar_baselines
bash scripts/run_fewlabel.sh                             # or: bash scripts/run_fewlabel.sh segformer_b0_n100
```

It passes `--ids <list>` and `--epoch-images 10000` to `train_segformer.py` and `train_yolo.py`: the images repeat, with new augmentation, until an epoch has 10,000. Both options work with any list of sample ids. The script has fixed lengths and batch sizes (32 for SegFormer-B0, 64 for YOLO26n-seg) and no short mode; on a small GPU, lower `--batch` in the script.

**3. Mirage, detector only (JAX).** `--ids-file` is the same option in the Mirage scripts.

```bash
conda activate solar_mirage
RUNS=$SOLAR_WORK/mirage/runs; IDS=$SOLAR_WORK/solar512/splits
for n in 100 500 2500; do
  python scripts/mirage_train_dense.py --name few_n$n --ids-file "$IDS/fewlabel_$n.txt" --rows 0 --steps 4000 --batch 16 --accumulate 4 \
      --lr 1e-3 --scope encoder --encoder-delay 860 --encoder-lr 3e-5 --jitter 0.7
  python scripts/mirage_predict_jax.py --run "$RUNS/few_n$n" --arm raw_n$n --split val --min-score 0.05
  python scripts/mirage_cutoff.py sweep "$SOLAR_WORK/preds/raw_n$n"             # prints the best cut-off for step 4
done
```

**4. Score it** with the cut-off from step 3. Mine were 0.225, 0.40 and 0.425 for 100, 500 and 2,500 images.

```bash
n=100; CUT=0.225
for s in val test test_full; do python scripts/mirage_predict_jax.py --run "$RUNS/few_n$n" --arm mirage_jax_n$n --split $s --min-score $CUT; done
python scripts/evaluate.py --arm mirage_jax_n$n --split val --select-presence
python scripts/evaluate.py --arm mirage_jax_n$n --split test
python scripts/fewlabel_table.py                         # $SOLAR_WORK/results/fewlabel__test.md, after all sizes and models
```

**5. Mirage in the CPU engine**, which I made for 2,500 images only:

```bash
LORA=$SOLAR_WORK/mirage/lora
python scripts/mirage_make_jsonl.py --out "$LORA/data_n2500" --ids-file "$IDS/fewlabel_2500.txt"
python scripts/mirage_lora.py --name few_n2500 --name-all --data "$LORA/data_n2500" --perception "$RUNS/few_n2500"
```

Then predict and score `$LORA/few_n2500/mirage.cact` as in [Prediction and scoring](../README.md#prediction-and-scoring), with the arm name `mirage_n2500`. The cut-off was 0.40. Run `python scripts/fewlabel_table.py` again afterwards, so that the table gets the engine row.

**The official fine-tuning on the same images:**

```bash
python scripts/mirage_make_jsonl.py --out official_n100 --ids-file "$IDS/fewlabel_100.txt" && cd official_n100
cactus mirage finetune train.jsonl validation.jsonl test.jsonl
cactus mirage build --lora checkpoints/mirage_lora.safetensors --out mirage.cact && cd ..
python scripts/mirage_predict.py --arm official_n100 --split val --subset report --weights official_n100/mirage.cact --rule names --min-score 0
python scripts/mirage_score_engine.py official_n100 report
```

## One file for several tasks

The joint run trains on panels and rehearses the published model's abilities on ordinary photos. It uses no COCO labels.

**1. Photos.** 4,000 random images of COCO train2017 (seed 0, about 650 MB); the decoder step uses the first 1,056 of them. The photos keep the licences of their Flickr authors.

```bash
conda activate solar_mirage
C=$SOLAR_WORK/coco_train; BASE=$SOLAR_WORK/mirage/published/mirage.cact
python scripts/coco_photos.py --out "$C"
```

**2. The published model's own answers** on the 1,056 photos, as the decoder's training text. Start several shards (`0/4` to `3/4`) in parallel to save time.

```bash
python -I scripts/mirage_retention.py predict --coco "$C" --name base_answers --weights "$BASE" --shard 0/1
cat "$C"/base_answers.*.jsonl > "$C/answers.jsonl"
```

**3. Detector and encoder.** Each step has 16 panel tiles and 16 photos. On the photos, the encoder features and head outputs must match those of the published model (`solar/mirage/keep.py`).

```bash
RUNS=$SOLAR_WORK/mirage/runs; LORA=$SOLAR_WORK/mirage/lora
python scripts/mirage_train_dense.py --name mirage_joint --rows 0 --steps 10000 --batch 16 --lr 1e-3 --scope encoder --encoder-delay 2140 --encoder-lr 3e-5 \
    --jitter 0.7 --keep-images "$C/images" --keep-batch 16 --keep-weight 4
```

This was run on a GPU with 48 GB. For a small GPU `--accumulate 4` splits both halves of the batch; a short run with the photos fitted in 6 GB (3.4 GB used, 1.4 s per step, so about 4 hours for the full length).

**4. Decoder:** 2,112 panel tiles and the 1,056 answers.

```bash
python scripts/mirage_make_jsonl.py --out "$LORA/data_joint" --train-per-source 704 --photo-answers "$C/answers.jsonl" --photos "$C/images"
python scripts/mirage_lora.py --name mirage_joint --name-all --data "$LORA/data_joint" --perception "$RUNS/mirage_joint"
```

**5. Panels.** As in [Prediction and scoring](../README.md#prediction-and-scoring), but with `--rule names` everywhere, because this file also reports other objects. The cut-off was 0.45.

```bash
W=$LORA/mirage_joint/mirage.cact; P=$SOLAR_WORK/preds; N=5
for i in $(seq 0 $((N-1))); do
  python scripts/mirage_predict.py --arm mirage_joint_raw --split val --weights "$W" --rule names --min-score 0 --threads 1 --shard $i/$N &
done; wait
python scripts/mirage_cutoff.py sweep "$P/mirage_joint_raw"
python scripts/mirage_cutoff.py apply "$P/mirage_joint_raw" "$P/mirage_joint" 0.45 val
bash scripts/mirage_predict_arm.sh mirage_joint "$W" $N --rule names --min-score 0.45
```

**6. General abilities**, on a fixed set of 500 COCO val2017 photos that are in neither training set. `$LORA/mirage_lora/mirage.cact` is the panel-only model from the [README's main run](../README.md#mirage); this document does not make it. `download --count N` fetches fewer photos for a short check.

```bash
V=$SOLAR_WORK/coco_val
python -I scripts/mirage_retention.py download --coco "$V"
python -I scripts/mirage_retention.py predict --coco "$V" --name base --weights "$BASE"
python -I scripts/mirage_retention.py predict --coco "$V" --name mirage_ft --weights "$LORA/mirage_lora/mirage.cact"
python -I scripts/mirage_retention.py predict --coco "$V" --name mirage_joint --weights "$W"
python -I scripts/mirage_retention.py score --coco "$V" base mirage_ft mirage_joint
```

## Hard negatives for YOLO26n-seg

Results: [results.md](results.md#hard-negatives-for-yolo26n-seg). The pool takes 14 GB and about 6 minutes to build; predicting it takes about
26 minutes on a laptop CPU. I trained the two runs in the cloud ([modal.md](modal.md)); the local training command below was not run at full length.
`build_bradbury_pool.py` runs in the main environment, the rest in the baselines environment.

```bash
B=yolo26n_seg_jit_onnx_fp32; POOL=$SOLAR_WORK/solar512_pool
python scripts/build_bradbury_pool.py                       # unused tiles of the training GeoTIFFs, and 12 complete validation GeoTIFFs
for s in val_full pool; do
  python scripts/predict_onnx.py --arm $B --kind yolo --weights "$SOLAR_WORK/weights/yolo26n_seg_jit_fp32.onnx" --split $s
done
python scripts/mine_hard_negatives.py --arm $B              # writes splits/hard_negatives.txt, splits/random_negatives.txt and a contact sheet

for r in hn rn; do for seed in 0 1; do
  [ $r = hn ] && IDS=$POOL/splits/hard_negatives.txt || IDS=$POOL/splits/random_negatives.txt
  [ $seed = 0 ] && N=yolo26n_seg_$r || N=yolo26n_seg_${r}_s$seed
  A=${N}_onnx_fp32; F=$SOLAR_WORK/weights/${N}_fp32.onnx
  python scripts/train_yolo.py --out "$SOLAR_WORK/runs/$N" --layout "$SOLAR_WORK/yolo_layout_$N" \
      --epochs 100 --batch 64 --jitter 0.7 --workers 8 --seed $seed --extra-ids $IDS
  python scripts/export_onnx.py --kind yolo --weights "$SOLAR_WORK/runs/$N/weights/best.pt" --out $F
  for s in val val_full; do python scripts/predict_onnx.py --arm $A --kind yolo --weights $F --split $s; done
  python scripts/evaluate.py --arm $A --split val --select-presence
done; done
H=yolo26n_seg_hn_onnx_fp32; R=yolo26n_seg_rn_onnx_fp32
ARMS=$B,$H,$R,yolo26n_seg_hn_s1_onnx_fp32,yolo26n_seg_rn_s1_onnx_fp32
python scripts/geotiff_breakdown.py --split val --arms $ARMS --reference $B,$H,$R --name hard_negatives_seeds

# the settings are fixed from here on
for N in yolo26n_seg_hn yolo26n_seg_rn yolo26n_seg_hn_s1 yolo26n_seg_rn_s1; do
  A=${N}_onnx_fp32; F=$SOLAR_WORK/weights/${N}_fp32.onnx
  for s in test test_full; do python scripts/predict_onnx.py --arm $A --kind yolo --weights $F --split $s; done
  python scripts/predict_onnx.py --arm $A --kind yolo --weights $F --split test --shift
  python scripts/evaluate_shift.py --arm $A --split test
  python scripts/evaluate.py --arm $A --split test
done
python scripts/geotiff_breakdown.py --arms $ARMS --reference $B,$H,$R --name hard_negatives_seeds
```
