# The solar512 dataset

One 512 x 512 dataset from BDAPPV and Bradbury, made by `scripts/build_solar512.py` (see the README for the commands), and the tiling code that training
and prediction share.

The build can be interrupted and rerun: finished units are recorded in `_state/` and skipped
unless their inputs or the builder code changed. Same code and seed give the same manifest.
Use a separate `--out` for each mode. Files from an earlier run that the new manifest does
not list are deleted from `--out`.

Sources are read from `BDAPPV/{google,ign}/*.parquet` and `Bradbury/`, in `$SOLAR_RAW` or else in the repository folder, and never modified.

## Layout

```
images/{train,val,test,test_full}/{sample_id}.png   512x512 RGB
masks/{split}/{sample_id}.png                       0 background, 255 panel; one per image
manifest.csv                                        one row per sample
instances.csv                                       one row per 8-connected panel region
yolo_seg/                                           Ultralytics layout; images are symlinks
splits/                                             origin ids per source and split, summary.json
qa/                                                 contact sheets with mask outlines
```

- `splits/fewlabel_{100,500,2500}.txt`: nested training subsets for the few-label experiment, sample ids, written by `scripts/make_fewlabel_splits.py`. A complete rebuild deletes them; run the script again.
- `sample_id`: `bdg_<id>` (Google), `bdi_<id>` (IGN), `brb_<image>_rRR_cCC` (Bradbury).
- `test_full` holds the tiles of 12 whole test GeoTIFFs that are not already in `test`. To
  get a whole image, select `in_test_full` rows by `origin_id` and use `solar.tiling.stitch`.
- `suspect_negative`: BDAPPV image without panels in its mask although its installation has a mask
  file at either provider (even an empty one), or panels at the other provider after masks of
  identical photos were merged (see Rules). `--sample` builds can miss the second case, because the
  other provider's sample may not be built. Some of these visibly contain panels (`qa/bdappv_mask_only_in_*.png`
  from `scripts/render_bdappv_disagreements.py`), so consider excluding them.
- `mask_merged`: BDAPPV sample whose mask was replaced by the merged one (see Rules).
- `no_imagery`: the crop is a provider placeholder (a blank or "no imagery here" image).
- `valid_w`, `valid_h`: unpadded extent of a Bradbury tile. Ignore pixels beyond it in metrics.
- `instances.csv` boxes are `x0,y0` inclusive, `x1,y1` exclusive, in 512 px coordinates.
  `hole_px` is background inside the outer contour, which the YOLO polygon fills.
  `in_yolo` is false where the contour has fewer than 3 points. `polygon_ids` lists the
  Bradbury polygons in the region; touching polygons form one instance.

## Rules

- BDAPPV keeps its own split, by French department, except that installations sharing a
  byte-identical photo across splits all go to test (listed in `summary.json`). Crops are stretched 400 -> 512 (bicubic;
  nearest for masks).
- Some BDAPPV photos occur byte-identical under several ids with different masks. Every copy gets
  the union of the group's masks, and its instances, YOLO label and `suspect_negative` follow from
  that (`solar/data/reconcile.py`; groups listed in `summary.json`). Placeholders are not merged.
  `scripts/reconcile_duplicate_masks.py` applies the same step to a dataset built before it existed.
- Bradbury is split by whole GeoTIFF, 70/15/15, stratified by city and by presence of
  polygons, seed 0. No resampling; zero padding on the right and bottom. Each split keeps all
  tiles with panels plus as many random empty tiles.
- Regions under 4 px stay in the mask but get no instance or YOLO label.
- Bradbury pixel coordinates are x, y from the top-left, 1-based (array index = value - 1).
  `scripts/check_bradbury_alignment.py` measures this and
  `scripts/render_bradbury_overlays.py` draws it.

## Tiling

```python
from solar.tiling import plan_stretch, split_image, stitch

tiles, plan = split_image(image)          # (N, 512, 512, C), zero padded
full = stitch(predictions, plan)          # original height x width, exact

tiles, plan = split_image(crop, plan=plan_stretch(400, 400))   # BDAPPV
back = stitch(probabilities, plan, method="bilinear")          # 400 x 400
```
