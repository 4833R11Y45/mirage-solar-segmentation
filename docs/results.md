# Results on the test split (7,789 images)

Written by `scripts/compare.py` and `scripts/evaluate_published.py`. An "arm" is one model in one version: `_jit` main runs with jitter, `_ft` of SegFormer-B0 and YOLO26n-seg the short runs
without it; `mirage_ft` is the fine-tuned Mirage in the CPU engine, `mirage_ft_jax` its detector alone on a GPU. Times are for an i5-13420H laptop.
`cpu_all_ms` uses 12 threads, `wasm_mt_ms` 4 threads.

| arm | label | images | params | file_mb | iou | iou_lo | iou_hi | f1 | macro_iou | iou_bdappv_google | iou_bdappv_ign | iou_bradbury | offcentre_google | offcentre_ign | presence_f1 | presence_fpr | instance_f1 | instance_cc_f1 | count_mae | bradbury_full_scored | bradbury_full_iou | bradbury_full_precision | bradbury_full_recall | bradbury_full_tile_fpr | cpu_1t_ms | cpu_all_ms | timing_on_idle_machine | wasm_1t_ms | wasm_mt_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| segformer_b0_ft_onnx_fp32 | 22 epochs, no jitter | 7,789 | 3,714,401 | 15.0 | 0.838 | 0.822 | 0.853 | 0.912 | 0.776 | 0.878 | 0.748 | 0.702 | 0.869 | 0.726 | 0.969 | 0.034 | 0.829 | 0.829 | 0.180 | yes | 0.564 | 0.681 | 0.767 | 0.071 | 223.3 | 125.2 | yes | 517.4 | 212.0 |
| segformer_b0_ft_onnx_int8 | 22 epochs, no jitter | 7,789 | 3,714,401 | 4.6 | 0.837 | 0.821 | 0.852 | 0.911 | 0.773 | 0.878 | 0.743 | 0.699 | 0.867 | 0.725 | 0.970 | 0.032 | 0.827 | 0.827 | 0.179 | yes | 0.582 | 0.717 | 0.756 | 0.068 | 145.6 | 89.6 | yes | 487.8 | 199.1 |
| yolo26n_seg_jit_onnx_fp32 | 100 epochs, jitter 0.7 | 7,789 | 2,703,783 | 11.1 | 0.833 | 0.820 | 0.846 | 0.909 | 0.767 | 0.878 | 0.731 | 0.692 | 0.876 | 0.736 | 0.976 | 0.024 | 0.846 | 0.866 | 0.188 | yes | 0.582 | 0.707 | 0.767 | 0.046 | 58.2 | 63.2 | yes | 174.3 | 77.7 |
| segformer_b0_jit_onnx_int8 | 40 epochs, jitter 0.7 | 7,789 | 3,714,401 | 4.6 | 0.832 | 0.817 | 0.846 | 0.908 | 0.771 | 0.871 | 0.743 | 0.700 | 0.873 | 0.741 | 0.965 | 0.036 | 0.825 | 0.825 | 0.194 | yes | 0.569 | 0.690 | 0.764 | 0.071 | 148.1 | 88.1 | yes | 481.5 | 191.4 |
| yolo26n_seg_jit_onnx_int8 | 100 epochs, jitter 0.7 | 7,789 | 2,703,783 | 3.5 | 0.831 | 0.817 | 0.843 | 0.907 | 0.767 | 0.874 | 0.731 | 0.697 | 0.867 | 0.737 | 0.975 | 0.025 | 0.829 | 0.860 | 0.214 | yes | 0.535 | 0.643 | 0.761 | 0.037 | 28.3 | 53.8 | yes | 124.3 | 58.4 |
| segformer_b0_jit_onnx_fp32 | 40 epochs, jitter 0.7 | 7,789 | 3,714,401 | 15.0 | 0.829 | 0.813 | 0.844 | 0.907 | 0.772 | 0.866 | 0.743 | 0.706 | 0.874 | 0.748 | 0.964 | 0.041 | 0.827 | 0.827 | 0.195 | yes | 0.555 | 0.658 | 0.779 | 0.071 | 222.6 | 125.9 | yes | 517.1 | 210.9 |
| yolo26n_seg_ft_onnx_int8 | 32 epochs | 7,789 | 2,703,783 | 3.5 | 0.809 | 0.780 | 0.832 | 0.895 | 0.750 | 0.848 | 0.727 | 0.675 | 0.215 | 0.691 | 0.972 | 0.029 | 0.827 | 0.851 | 0.207 | yes | 0.459 | 0.532 | 0.769 | 0.086 | 29.3 | 49.3 | yes | 124.5 | 59.2 |
| yolo26n_seg_ft_onnx_fp32 | 32 epochs | 7,789 | 2,703,783 | 11.1 | 0.798 | 0.764 | 0.826 | 0.888 | 0.742 | 0.834 | 0.725 | 0.666 | 0.287 | 0.692 | 0.971 | 0.034 | 0.840 | 0.852 | 0.187 | yes | 0.421 | 0.479 | 0.777 | 0.081 | 57.5 | 60.6 | yes | 175.3 | 77.6 |
| mirage_ft_jax | training form: JAX, GPU, encoder + head, no decoder | 7,789 | 8,090,551 | 32.4 | 0.768 | 0.749 | 0.785 | 0.868 | 0.653 | 0.836 | 0.674 | 0.450 | 0.773 | 0.652 | 0.946 | 0.054 | 0.774 | 0.766 | 0.258 | yes | 0.289 | 0.373 | 0.560 | 0.140 | n/a | n/a | n/a | n/a | n/a |
| mirage_ft | deployable form of the same run: .cact with 2-bit attention weights, CPU engine, with decoder | 7,789 | 51,258,312 | 21.6 | 0.763 | 0.743 | 0.780 | 0.865 | 0.645 | 0.832 | 0.674 | 0.430 | 0.772 | 0.654 | 0.946 | 0.055 | 0.772 | 0.763 | 0.258 | yes | 0.285 | 0.370 | 0.553 | 0.142 | 2640.4 | 688.0 | yes | 911.1 | n/a |
| mirage_base | published weights | 7,789 | 51,258,312 | 21.6 | 0.071 | 0.056 | 0.089 | 0.132 | 0.050 | 0.084 | 0.062 | 0.004 | 0.058 | 0.041 | 0.231 | 0.033 | 0.034 | 0.024 | 0.897 | yes | 0.000 | 0.000 | 0.000 | 0.026 | n/a | n/a | n/a | n/a | n/a |

IoU, F1, precision and recall are over all pixels; `iou_lo`/`iou_hi` is the 95% bootstrap interval over images.

Notes:

- `iou_bradbury` is on tiles that are about 50% positive by construction (11.6% in the full Bradbury set).
  The `bradbury_full_*` columns score every tile of 12 complete GeoTIFFs and are the realistic-prevalence numbers.
- `offcentre_*`: the same BDAPPV tiles moved by 96 px, to compare with `iou_bdappv_*`. BDAPPV photos are centred on the installation, so a large
  drop means the model relies on the position. Some content leaves the tile and some is mirrored, so a small drop is expected.
- Every arm, YOLO included, is scored against the PNG masks, not against YOLO labels.
- Label noise: byte-identical BDAPPV photos had different masks in 20 groups; the dataset now gives them the union
  (`mask_merged`). 45 test samples are still duplicate photos of other test samples. IGN rows without a mask whose Google twin has one are excluded.

## Difference to `segformer_b0_jit_onnx_fp32`, 95% interval

Paired bootstrap over installations / GeoTIFFs. An interval that excludes 0 is a real difference on this test set.

| arm | minus | micro_iou_diff_lo | micro_iou_diff_hi | macro_iou_diff_lo | macro_iou_diff_hi | micro_f1_diff_lo | micro_f1_diff_hi | micro_instance_f1_diff_lo | micro_instance_f1_diff_hi |
|---|---|---|---|---|---|---|---|---|---|
| segformer_b0_ft_onnx_fp32 | segformer_b0_jit_onnx_fp32 | 0.000 | 0.020 | -0.013 | 0.024 | 0.000 | 0.012 | -0.005 | 0.010 |
| segformer_b0_ft_onnx_int8 | segformer_b0_jit_onnx_fp32 | -0.000 | 0.019 | -0.016 | 0.020 | -0.000 | 0.011 | -0.008 | 0.008 |
| yolo26n_seg_jit_onnx_fp32 | segformer_b0_jit_onnx_fp32 | -0.006 | 0.016 | -0.020 | 0.013 | -0.004 | 0.010 | -0.001 | 0.034 |
| segformer_b0_jit_onnx_int8 | segformer_b0_jit_onnx_fp32 | -0.002 | 0.011 | -0.004 | 0.004 | -0.001 | 0.007 | -0.009 | 0.003 |
| yolo26n_seg_jit_onnx_int8 | segformer_b0_jit_onnx_fp32 | -0.008 | 0.012 | -0.015 | 0.008 | -0.005 | 0.007 | -0.017 | 0.018 |
| yolo26n_seg_ft_onnx_int8 | segformer_b0_jit_onnx_fp32 | -0.050 | 0.000 | -0.042 | -0.002 | -0.030 | 0.000 | -0.018 | 0.016 |
| yolo26n_seg_ft_onnx_fp32 | segformer_b0_jit_onnx_fp32 | -0.068 | -0.005 | -0.053 | -0.008 | -0.042 | -0.003 | -0.002 | 0.026 |
| mirage_ft_jax | segformer_b0_jit_onnx_fp32 | -0.080 | -0.043 | -0.147 | -0.092 | -0.050 | -0.027 | -0.068 | -0.039 |
| mirage_ft | segformer_b0_jit_onnx_fp32 | -0.087 | -0.047 | -0.152 | -0.098 | -0.054 | -0.030 | -0.070 | -0.041 |
| mirage_base | segformer_b0_jit_onnx_fp32 | -0.777 | -0.738 | -0.748 | -0.688 | -0.802 | -0.746 | -0.814 | -0.772 |

## Off-centre test (BDAPPV, IoU)

`mirror`: tile moved by 96 px, border mirrored. `flat`: same, border black, so the frame of the photo stays visible. High on `flat` and low on `mirror` means that the model finds the middle of the photo, not only the panel.

`yolo26n_seg_ft` is YOLO26n-seg without jitter with my first, milder augmentation settings; `yolo26n_seg_stock` is the same run with the stock Ultralytics settings. Both ran 32 epochs. Details and commands: [baselines_notes.md](baselines_notes.md).

| arm | google_centred | google_mirror | google_flat | ign_centred | ign_mirror | ign_flat |
|---|---|---|---|---|---|---|
| segformer_b0_ft_onnx_fp32 | 0.878 | 0.869 | 0.876 | 0.748 | 0.726 | 0.737 |
| segformer_b0_ft_onnx_int8 | 0.878 | 0.867 | n/a | 0.743 | 0.725 | n/a |
| yolo26n_seg_jit_onnx_fp32 | 0.878 | 0.876 | 0.880 | 0.731 | 0.736 | 0.747 |
| segformer_b0_jit_onnx_int8 | 0.871 | 0.873 | n/a | 0.743 | 0.741 | n/a |
| yolo26n_seg_jit_onnx_int8 | 0.874 | 0.867 | n/a | 0.731 | 0.737 | n/a |
| segformer_b0_jit_onnx_fp32 | 0.866 | 0.874 | 0.877 | 0.743 | 0.748 | 0.753 |
| yolo26n_seg_ft_onnx_int8 | 0.848 | 0.215 | n/a | 0.727 | 0.691 | n/a |
| yolo26n_seg_ft_onnx_fp32 | 0.834 | 0.287 | 0.877 | 0.725 | 0.692 | 0.747 |
| yolo26n_seg_stock_onnx_fp32 | 0.868 | 0.628 | 0.880 | 0.722 | 0.706 | 0.746 |
| mirage_ft_jax | 0.836 | 0.773 | n/a | 0.674 | 0.652 | n/a |
| mirage_ft | 0.832 | 0.772 | n/a | 0.674 | 0.654 | n/a |
| mirage_base | 0.084 | 0.058 | n/a | 0.062 | 0.041 | n/a |

## Complete GeoTIFFs: where the errors are

The 12 complete Bradbury GeoTIFFs have 1,188 tiles and 1,014 of them hold no panel. This table separates those tiles from the 174 with a panel
(`python scripts/geotiff_breakdown.py`).

| arm | IoU, Bradbury test tiles | IoU, GeoTIFF tiles with a panel | IoU, all GeoTIFF tiles | precision, tiles with a panel | precision, all tiles | recall | empty tiles with a false panel | false-positive pixels on empty tiles |
|---|---|---|---|---|---|---|---|---|
| yolo26n_seg_jit_onnx_fp32 | 0.692 | 0.678 | 0.582 | 0.853 | 0.707 | 0.767 | 47 (4.6%) | 59% |
| yolo26n_seg_jit_onnx_int8 | 0.697 | 0.654 | 0.535 | 0.824 | 0.643 | 0.761 | 38 (3.7%) | 61% |
| segformer_b0_jit_onnx_fp32 | 0.706 | 0.688 | 0.555 | 0.854 | 0.658 | 0.779 | 72 (7.1%) | 67% |
| segformer_b0_jit_onnx_int8 | 0.700 | 0.686 | 0.569 | 0.871 | 0.690 | 0.764 | 72 (7.1%) | 67% |
| mirage_ft | 0.430 | 0.465 | 0.285 | 0.744 | 0.370 | 0.553 | 144 (14.2%) | 80% |
| mirage_ft_jax | 0.450 | 0.471 | 0.289 | 0.748 | 0.373 | 0.560 | 142 (14.0%) | 80% |

Notes:

- For SegFormer-B0 and YOLO26n-seg almost the whole drop from the Bradbury test tiles to the complete images comes from tiles without a panel:
  on the tiles with a panel the IoU is within 0.02 of the test tiles (0.04 for YOLO26n-seg int8).
- A small share of the empty tiles carries most of the false-positive pixels: 47 tiles (4.6%) for YOLO26n-seg fp32, 72 (7.1%) for SegFormer-B0, 144 (14.2%) for Mirage.
- The training set is not short of empty tiles: half of the Bradbury training tiles (5,135 of 10,270) and about half of all training tiles hold no panel.
- Mirage is also weaker on the tiles with a panel (0.465), so empty tiles explain only part of its result.
- Some of these false panels are missing labels. I looked at the 24 largest of the 47 empty tiles that YOLO26n-seg fp32 marks (81% of its false-positive
  pixels on empty tiles): about 5 look like real panels without a label and hold 30% of those pixels, about 10 are clear errors (pergolas, patio covers,
  skylights, bleachers, a tarp) and 9 I could not decide from the image. The labels were left as they are.

## Hard negatives for YOLO26n-seg

An attempt to remove the false panels on empty tiles. The training GeoTIFFs of Bradbury hold 31,626 empty tiles that the training set does not use.
The jitter model marks a panel on 669 of them (2.1%); these are the hard negatives, mostly ribbed metal roofs, storage units, greenhouses and
stadium seating. The new runs repeat the jitter recipe (100 epochs) with 669 extra empty tiles: `hn` with the hard negatives, `rn` with 669
random tiles of the same pool as a control, each with training seeds 0 and 1. The baseline has seed 0 only. Thresholds were chosen on validation
before the test images were predicted, and test was predicted once per run. Commands: [extra_experiments.md](extra_experiments.md).

Test, fp32 ONNX:

| run | IoU, all test tiles | Bradbury test tiles: IoU | precision | recall | 12 complete GeoTIFFs: IoU | precision | recall | empty tiles with a false panel (of 1,014) | off-centre Google / IGN |
|---|---|---|---|---|---|---|---|---|---|
| baseline (`yolo26n_seg_jit`) | 0.833 | 0.692 | 0.833 | 0.803 | 0.582 | 0.707 | 0.767 | 47 | 0.876 / 0.736 |
| `hn`, seed 0 | 0.832 | 0.637 | 0.838 | 0.727 | 0.627 | 0.799 | 0.745 | 20 | 0.876 / 0.736 |
| `hn`, seed 1 | 0.832 | 0.612 | 0.848 | 0.687 | 0.633 | 0.788 | 0.763 | 21 | 0.880 / 0.741 |
| `rn`, seed 0 | 0.832 | 0.660 | 0.841 | 0.754 | 0.601 | 0.767 | 0.735 | 27 | 0.882 / 0.742 |
| `rn`, seed 1 | 0.834 | 0.672 | 0.853 | 0.760 | 0.526 | 0.632 | 0.759 | 40 | 0.876 / 0.735 |

Minus the baseline, with 95% intervals from drawing the 12 GeoTIFFs with replacement:

| run | IoU, complete GeoTIFFs | empty tiles with a false panel | IoU, Bradbury test tiles |
|---|---|---|---|
| `hn`, seed 0 | +0.045 (+0.012 to +0.090) | -27 (-42 to -13) | -0.054 (-0.093 to -0.018) |
| `hn`, seed 1 | +0.051 (+0.027 to +0.069) | -26 (-39 to -14) | -0.080 (-0.165 to -0.005) |
| `rn`, seed 0 | +0.019 (-0.011 to +0.061) | -20 (-31 to -10) | -0.032 (-0.076 to -0.002) |
| `rn`, seed 1 | -0.055 (-0.115 to +0.005) | -7 (-17 to +2) | -0.020 (-0.053 to +0.014) |

Validation (12 complete validation GeoTIFFs, 1,092 empty tiles):

| run | IoU, all val tiles | Bradbury val tiles: IoU | recall | 12 complete GeoTIFFs: IoU | the same without the largest tile | empty tiles with a false panel |
|---|---|---|---|---|---|---|
| baseline | 0.815 | 0.707 | 0.789 | 0.487 | 0.475 | 51 |
| `hn`, seed 0 | 0.804 | 0.685 | 0.749 | 0.412 | 0.447 | 25 |
| `hn`, seed 1 | 0.804 | 0.661 | 0.719 | 0.305 | 0.439 | 26 |
| `rn`, seed 0 | 0.802 | 0.677 | 0.739 | 0.359 | 0.470 | 39 |
| `rn`, seed 1 | 0.807 | 0.664 | 0.735 | 0.328 | 0.438 | 52 |

What I take from it:

- **Hard negatives halve the false panels.** Both seeds agree on both sets of GeoTIFFs (47 to 20 and 21 on test, 51 to 25 and 26 on validation).
- **Random empty tiles do not do this reliably.** One seed gives 27 and 39 tiles, the other 40 and 52, which is no better than the baseline. With
  seed 0 alone I first read this as "random tiles give much of the same effect"; the second seed does not support that.
- **Hard negatives cost recall on the ordinary Bradbury tiles** in both seeds (0.803 to 0.727 and 0.687), and the IoU there falls from 0.692 to
  0.637 and 0.612. The two control runs lose less (0.754 and 0.760).
- **IoU on the complete test GeoTIFFs improves with hard negatives in both seeds** (+0.045 and +0.051). The validation GeoTIFFs show no gain. Their
  figure is a weak measure: one tile of a solar farm holds 47% of the panel pixels of those 12 images, and the runs find between 11% and 55% of it.
  Without that tile all five runs are within 0.04 of each other.
- **Limits.** The baseline has one seed, so every difference to it mixes the effect of the tiles with the variation between training runs. All four
  new runs have lower Bradbury recall than the baseline, so its seed may have been a good one. Two seeds give only a rough idea of the spread.
- **Not a clear win.** If false panels on empty roofs cost more than missed panels, a `hn` model is the better choice; for the benchmark the
  baseline stays as it is. About 4 to 6 of the 60 largest hard negatives may be real panels or solar pool heating without a label; they were left in.

## Scored as in the publications

Written by `scripts/evaluate_published.py`.

| data | model | protocol | n | batch-mean IoU | batch-mean F1 | pooled IoU | pooled F1 | instance F1 |
|---|---|---|---|---|---|---|---|---|
| google | DeepLabV3-ResNet101, trained on Google | published: huggingface.co/gabrielkasmi/bdappv-models, train/README.md | - | 0.884 | 0.937 | - | - | - |
| google | mirage_base | official test positives, 400 px | 1935 | 0.060 | 0.101 | 0.096 | 0.174 | 0.037 |
| google | mirage_ft | official test positives, 400 px | 1935 | 0.845 | 0.913 | 0.849 | 0.918 | 0.917 |
| google | segformer_b0_ft_onnx_fp32 | official test positives, 400 px | 1935 | 0.888 | 0.939 | 0.893 | 0.943 | 0.944 |
| google | segformer_b0_ft_onnx_int8 | official test positives, 400 px | 1935 | 0.887 | 0.938 | 0.892 | 0.943 | 0.941 |
| google | segformer_b0_jit_onnx_fp32 | official test positives, 400 px | 1935 | 0.884 | 0.937 | 0.889 | 0.941 | 0.936 |
| google | segformer_b0_jit_onnx_int8 | official test positives, 400 px | 1935 | 0.882 | 0.935 | 0.887 | 0.940 | 0.938 |
| google | yolo26n_seg_ft | official test positives, 400 px | 1935 | 0.874 | 0.929 | 0.850 | 0.919 | 0.952 |
| google | yolo26n_seg_ft_onnx_fp32 | official test positives, 400 px | 1935 | 0.874 | 0.929 | 0.850 | 0.919 | 0.952 |
| google | yolo26n_seg_ft_onnx_int8 | official test positives, 400 px | 1935 | 0.875 | 0.931 | 0.862 | 0.926 | 0.952 |
| google | yolo26n_seg_jit_onnx_fp32 | official test positives, 400 px | 1935 | 0.886 | 0.938 | 0.887 | 0.940 | 0.957 |
| google | yolo26n_seg_jit_onnx_int8 | official test positives, 400 px | 1935 | 0.882 | 0.936 | 0.883 | 0.938 | 0.950 |
| google | mirage_ft_jax | official test positives, 400 px | 1935 | 0.847 | 0.915 | 0.852 | 0.920 | 0.919 |
| ign | DeepLabV3-ResNet101, trained on IGN | published: huggingface.co/gabrielkasmi/bdappv-models, train/README.md | - | 0.735 | 0.844 | - | - | - |
| ign | SegFormer-B0, 416 px, trained on IGN | published: huggingface.co/gabrielkasmi/bdappv-models, segformer-b0/README.md | - | 0.736 | 0.844 | 0.745 | 0.854 | 0.855 |
| ign | mirage_base | official test positives, 400 px | 1239 | 0.059 | 0.095 | 0.091 | 0.167 | 0.040 |
| ign | mirage_ft | official test positives, 400 px | 1239 | 0.687 | 0.809 | 0.697 | 0.821 | 0.849 |
| ign | segformer_b0_ft_onnx_fp32 | official test positives, 400 px | 1239 | 0.754 | 0.856 | 0.761 | 0.864 | 0.884 |
| ign | segformer_b0_ft_onnx_int8 | official test positives, 400 px | 1239 | 0.748 | 0.853 | 0.756 | 0.861 | 0.875 |
| ign | segformer_b0_jit_onnx_fp32 | official test positives, 400 px | 1239 | 0.752 | 0.855 | 0.760 | 0.864 | 0.888 |
| ign | segformer_b0_jit_onnx_int8 | official test positives, 400 px | 1239 | 0.748 | 0.852 | 0.756 | 0.861 | 0.878 |
| ign | yolo26n_seg_ft | official test positives, 400 px | 1239 | 0.737 | 0.845 | 0.743 | 0.852 | 0.892 |
| ign | yolo26n_seg_ft_onnx_fp32 | official test positives, 400 px | 1239 | 0.737 | 0.845 | 0.743 | 0.852 | 0.892 |
| ign | yolo26n_seg_ft_onnx_int8 | official test positives, 400 px | 1239 | 0.735 | 0.844 | 0.743 | 0.852 | 0.888 |
| ign | yolo26n_seg_jit_onnx_fp32 | official test positives, 400 px | 1239 | 0.745 | 0.851 | 0.750 | 0.857 | 0.892 |
| ign | yolo26n_seg_jit_onnx_int8 | official test positives, 400 px | 1239 | 0.743 | 0.849 | 0.749 | 0.856 | 0.892 |
| ign | mirage_ft_jax | official test positives, 400 px | 1239 | 0.685 | 0.808 | 0.694 | 0.820 | 0.849 |
| bradbury_3_cities | SolarMapper (different split) | published: arXiv:1902.10895v1, tables 1 and 2 | - | - | - | 0.670 | - | 0.760 |
| bradbury_3_cities | mirage_base | test tiles | 1730 | - | - | 0.004 | 0.009 | 0.002 |
| bradbury_3_cities | mirage_base | complete GeoTIFFs | 9 | - | - | 0.000 | 0.000 | 0.000 |
| bradbury_3_cities | mirage_ft | test tiles | 1730 | - | - | 0.434 | 0.605 | 0.592 |
| bradbury_3_cities | mirage_ft | complete GeoTIFFs | 9 | - | - | 0.201 | 0.335 | 0.337 |
| bradbury_3_cities | segformer_b0_ft_onnx_fp32 | test tiles | 1730 | - | - | 0.701 | 0.824 | 0.722 |
| bradbury_3_cities | segformer_b0_ft_onnx_fp32 | complete GeoTIFFs | 9 | - | - | 0.478 | 0.646 | 0.548 |
| bradbury_3_cities | segformer_b0_ft_onnx_int8 | test tiles | 1730 | - | - | 0.697 | 0.822 | 0.719 |
| bradbury_3_cities | segformer_b0_ft_onnx_int8 | complete GeoTIFFs | 9 | - | - | 0.499 | 0.666 | 0.554 |
| bradbury_3_cities | segformer_b0_jit_onnx_fp32 | test tiles | 1730 | - | - | 0.704 | 0.826 | 0.726 |
| bradbury_3_cities | segformer_b0_jit_onnx_fp32 | complete GeoTIFFs | 9 | - | - | 0.468 | 0.638 | 0.569 |
| bradbury_3_cities | segformer_b0_jit_onnx_int8 | test tiles | 1730 | - | - | 0.697 | 0.822 | 0.724 |
| bradbury_3_cities | segformer_b0_jit_onnx_int8 | complete GeoTIFFs | 9 | - | - | 0.474 | 0.643 | 0.537 |
| bradbury_3_cities | yolo26n_seg_ft | test tiles | 1730 | - | - | 0.667 | 0.800 | 0.757 |
| bradbury_3_cities | yolo26n_seg_ft | complete GeoTIFFs | 9 | - | - | 0.329 | 0.495 | 0.628 |
| bradbury_3_cities | yolo26n_seg_ft_onnx_fp32 | test tiles | 1730 | - | - | 0.667 | 0.800 | 0.757 |
| bradbury_3_cities | yolo26n_seg_ft_onnx_fp32 | complete GeoTIFFs | 9 | - | - | 0.329 | 0.495 | 0.628 |
| bradbury_3_cities | yolo26n_seg_ft_onnx_int8 | test tiles | 1730 | - | - | 0.677 | 0.807 | 0.758 |
| bradbury_3_cities | yolo26n_seg_ft_onnx_int8 | complete GeoTIFFs | 9 | - | - | 0.366 | 0.536 | 0.591 |
| bradbury_3_cities | yolo26n_seg_jit_onnx_fp32 | test tiles | 1730 | - | - | 0.690 | 0.817 | 0.782 |
| bradbury_3_cities | yolo26n_seg_jit_onnx_fp32 | complete GeoTIFFs | 9 | - | - | 0.516 | 0.681 | 0.681 |
| bradbury_3_cities | yolo26n_seg_jit_onnx_int8 | test tiles | 1730 | - | - | 0.696 | 0.821 | 0.771 |
| bradbury_3_cities | yolo26n_seg_jit_onnx_int8 | complete GeoTIFFs | 9 | - | - | 0.447 | 0.618 | 0.663 |
| bradbury_3_cities | mirage_ft_jax | test tiles | 1730 | - | - | 0.455 | 0.625 | 0.596 |
| bradbury_3_cities | mirage_ft_jax | complete GeoTIFFs | 9 | - | - | 0.205 | 0.341 | 0.341 |

Notes:

- Masks were resized from 512 to 400 px by nearest neighbour after thresholding, for every arm: prediction files hold no probabilities.
- The published BDAPPV models were each trained on one provider; mine are trained on both providers and Bradbury.
- The published SegFormer-B0 ran at 416 px, DeepLabV3 at 400 px, mine at 512 px. Predictions are brought back to 400 px.
- Published thresholds are 0.5; mine are chosen on val.
- Batches follow metadata.csv. The batch mean depends on the order, which the publications do not state precisely.
- The dataset merges the masks of byte-identical photos. Two test samples are affected; this table uses their original masks.
- SolarMapper used two-fold cross-validation over three cities with unpublished folds: a different split, for orientation only.
- Bradbury tiles are about half positive by selection; the complete GeoTIFFs have the real share of empty tiles.

## Few labelled images

Written by `scripts/fewlabel_table.py`. How to repeat it: [extra_experiments.md](extra_experiments.md).

| training images | model | arm | IoU (95% interval) | Google | IGN | Bradbury | GeoTIFFs, IoU | instance F1 | val IoU |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 100 | SegFormer-B0 | `segformer_b0_n100` | 0.622 (0.591-0.652) | 0.662 | 0.569 | 0.410 | 0.317 | 0.648 | 0.568 |
| 100 | YOLO26n-seg | `yolo26n_seg_n100` | 0.525 (0.499-0.548) | 0.569 | 0.435 | 0.358 | 0.215 | 0.429 | 0.474 |
| 100 | Mirage | `mirage_n100` | not run |  |  |  |  |  |  |
| 100 | Mirage, detector only (JAX) | `mirage_jax_n100` | 0.552 (0.523-0.577) | 0.608 | 0.479 | 0.284 | 0.143 | 0.602 | 0.467 |
| 500 | SegFormer-B0 | `segformer_b0_n500` | 0.739 (0.708-0.762) | 0.781 | 0.647 | 0.583 | 0.397 | 0.728 | 0.711 |
| 500 | YOLO26n-seg | `yolo26n_seg_n500` | 0.679 (0.655-0.700) | 0.713 | 0.607 | 0.561 | 0.239 | 0.696 | 0.621 |
| 500 | Mirage | `mirage_n500` | not run |  |  |  |  |  |  |
| 500 | Mirage, detector only (JAX) | `mirage_jax_n500` | 0.661 (0.630-0.685) | 0.713 | 0.585 | 0.420 | 0.198 | 0.720 | 0.617 |
| 2,500 | SegFormer-B0 | `segformer_b0_n2500` | 0.783 (0.767-0.799) | 0.834 | 0.691 | 0.570 | 0.416 | 0.740 | 0.732 |
| 2,500 | YOLO26n-seg | `yolo26n_seg_n2500` | 0.728 (0.707-0.746) | 0.776 | 0.647 | 0.530 | 0.282 | 0.759 | 0.676 |
| 2,500 | Mirage | `mirage_n2500` | 0.730 (0.711-0.747) | 0.795 | 0.625 | 0.441 | 0.233 | 0.734 | 0.667 |
| 2,500 | Mirage, detector only (JAX) | `mirage_jax_n2500` | 0.721 (0.699-0.743) | 0.779 | 0.624 | 0.465 | 0.247 | 0.733 | 0.669 |
| 39,546 | SegFormer-B0 | `segformer_b0_jit_onnx_fp32` | 0.829 (0.813-0.844) | 0.866 | 0.743 | 0.706 | 0.555 | 0.827 | 0.798 |
| 39,546 | YOLO26n-seg | `yolo26n_seg_jit_onnx_fp32` | 0.833 (0.820-0.846) | 0.878 | 0.731 | 0.692 | 0.582 | 0.846 | 0.815 |
| 39,546 | Mirage | `mirage_ft` | 0.763 (0.743-0.780) | 0.832 | 0.674 | 0.430 | 0.285 | 0.772 | 0.706 |
| 39,546 | Mirage, detector only (JAX) | `mirage_ft_jax` | 0.768 (0.749-0.785) | 0.836 | 0.674 | 0.450 | 0.289 | 0.774 | 0.706 |

- The training sets are nested (100 inside 500 inside 2,500), drawn with seed 0 in the source and panel proportions of the full training set (`scripts/make_fewlabel_splits.py`).
- SegFormer-B0 and YOLO26n-seg: same recipe as the full runs with jitter 0.7, but the same number of steps at every size (3,120 at batch 32 and 3,925 at batch 64), fixed
  before any result was seen. The full runs have 49,400 and 61,800 steps, so the step from 2,500 to 39,546 images also contains longer training.
- Mirage: same recipe as the full run, 4,000 steps at batch 16 for every size with the encoder moving from step 860, also fixed before any result was seen. The full run has 14,000 steps.
  The last weights are used, and only the score cut-off is chosen on val. The form with decoder and CPU engine was made for 2,500 images only.
- YOLO26n-seg: Ultralytics chooses the optimiser by run length, AdamW for these short runs and MuSGD for the full run.
- Thresholds, and for the two baselines the epoch, are chosen on the full val split (7,855 images), which is much larger than the small training sets: with few labels in reality there would be no such val split.
- One subset and one seed per size. The intervals cover the choice of test images, not the choice of training images.
- IoU is pooled over all pixels. GeoTIFFs: 12 complete Bradbury images.

### Differences between models at each size, 95% interval

Paired bootstrap over installations / GeoTIFFs. An interval that excludes 0 is a real difference between these trained models on this test set.

| training images | difference | IoU | IoU, mean of sources | instance F1 |
| --- | --- | --- | --- | --- |
| 100 | SegFormer-B0 minus YOLO26n-seg | +0.076 to +0.120 | +0.070 to +0.117 | +0.202 to +0.238 |
| 100 | SegFormer-B0 minus Mirage, detector only (JAX) | +0.053 to +0.088 | +0.067 to +0.113 | +0.029 to +0.061 |
| 100 | YOLO26n-seg minus Mirage, detector only (JAX) | -0.045 to -0.009 | -0.019 to +0.015 | -0.199 to -0.149 |
| 500 | SegFormer-B0 minus YOLO26n-seg | +0.038 to +0.083 | +0.009 to +0.078 | +0.017 to +0.051 |
| 500 | SegFormer-B0 minus Mirage, detector only (JAX) | +0.058 to +0.100 | +0.067 to +0.123 | -0.004 to +0.019 |
| 500 | YOLO26n-seg minus Mirage, detector only (JAX) | -0.003 to +0.038 | +0.033 to +0.074 | -0.042 to -0.009 |
| 2,500 | SegFormer-B0 minus YOLO26n-seg | +0.033 to +0.077 | +0.015 to +0.084 | -0.034 to -0.002 |
| 2,500 | SegFormer-B0 minus Mirage | +0.040 to +0.067 | +0.052 to +0.105 | -0.006 to +0.017 |
| 2,500 | SegFormer-B0 minus Mirage, detector only (JAX) | +0.040 to +0.085 | +0.043 to +0.111 | -0.006 to +0.019 |
| 2,500 | YOLO26n-seg minus Mirage | -0.025 to +0.021 | -0.006 to +0.063 | +0.006 to +0.043 |
| 2,500 | YOLO26n-seg minus Mirage, detector only (JAX) | -0.012 to +0.025 | -0.005 to +0.059 | +0.009 to +0.043 |
| 2,500 | Mirage minus Mirage, detector only (JAX) | -0.007 to +0.029 | -0.018 to +0.012 | -0.005 to +0.008 |
| 39,546 | SegFormer-B0 minus YOLO26n-seg | -0.016 to +0.006 | -0.013 to +0.020 | -0.034 to +0.001 |
| 39,546 | SegFormer-B0 minus Mirage | +0.047 to +0.087 | +0.098 to +0.152 | +0.041 to +0.070 |
| 39,546 | SegFormer-B0 minus Mirage, detector only (JAX) | +0.043 to +0.080 | +0.092 to +0.147 | +0.039 to +0.068 |
| 39,546 | YOLO26n-seg minus Mirage | +0.055 to +0.089 | +0.092 to +0.151 | +0.058 to +0.089 |
| 39,546 | YOLO26n-seg minus Mirage, detector only (JAX) | +0.050 to +0.083 | +0.084 to +0.146 | +0.057 to +0.087 |
| 39,546 | Mirage minus Mirage, detector only (JAX) | -0.010 to -0.001 | -0.018 to -0.000 | -0.004 to +0.000 |

**The official route.** `cactus mirage finetune` with its default settings on the same images, scored on 600 val tiles (not on test) through the CPU engine, against training the detector as in this repository:

| | pooled IoU | tiles with panels where some are found |
|---|---|---|
| published file | 0.039 | 9% |
| official fine-tuning, 100 images | 0.015 | 20% |
| official fine-tuning, 500 images | 0.000, no boxes at all | 0% |
| detector training, 100 images (JAX) | 0.430 | 82% |

It trains the text decoder only. The detector stays frozen, so the model can learn to say that there are panels, but not where.

## One file for several tasks

500 photos of COCO val2017 with 3,645 labelled boxes, default `describe()` call, scored by `scripts/mirage_retention.py`. Intervals are 95% bootstraps over images.

| | published | panels only (`mirage_ft`) | joint (`mirage_joint`) |
|---|---|---|---|
| photos with a detection | 99.4% | 34.4% | 97.4% |
| detections per photo | 10.1 | 0.8 | 15.0 |
| box recall at IoU 0.5, any name | 0.335 (0.309-0.362) | 0.003 (0.001-0.005) | 0.426 (0.401-0.454) |
| box recall, right name | 0.205 (0.186-0.225) | 0.000 | 0.199 (0.178-0.220) |
| share of detections with a COCO name that are correct | 0.332 | 0 | 0.176 |
| different names used | 620 | 1 | 457 |
| **Panels, val, pooled IoU** | 0.061 | 0.706 | 0.626 |
| **Panels, test, pooled IoU** | 0.071 (0.056-0.089) | 0.763 (0.743-0.780) | 0.635 (0.592-0.675) |
| Panels, test: Google / IGN / Bradbury | 0.084 / 0.062 / 0.004 | 0.832 / 0.674 / 0.430 | 0.703 / 0.523 / 0.334 |
| Panels, test, instance F1 | 0.034 | 0.772 | 0.724 |

- A box counts as found when a detection overlaps it at IoU 0.5. Names are matched to COCO's with a fixed list of synonyms, so recall with the right name is a lower bound for all three files.
  COCO does not label every object, so the correct share is low for all.
- Panel IoU of the panels-only file minus the joint file on test: 0.085 to 0.174 (95% interval, paired).
- On the 600 val tiles the joint detector alone reaches 0.689 (JAX), but 0.599 through the engine, because the decoder does not name every panel. The panels-only file reaches 0.780 there.
- One run each, with 10,000 steps for the joint file and 14,000 for the panels-only file. Reading text and relations between objects were not scored.

The first five photos of the fixed subset, not picked by eye:

| photo | published | panels only | joint |
|---|---|---|---|
| 139 | living room, warm; television, fireplace, 11 chairs, dining table | "solar panels: none" | living room, warm, cozy; fireplace (19 times), armchair, 3 windows, rug |
| 285 | outdoors, green grass; dog, ears, eye, nose | "solar panels: none" | grassy field; dog, ears, eyes, nose |
| 1000 | park, sunny; 10 children, tent, ball, bag | "solar panels: present, 2" | park, sunny; child (46 times) |
| 1353 | room, wooden floor; 5 children, drum, chair | "solar panels: present, 1" | indoor room, wooden floor; 7 girls, boy, 2 drums, chair |
| 1761 | bridge over water, overcast; 2 airplanes, bridge, 4 persons | "solar panels: none" | bridge, overcast; 2 airplanes, bridge, 4 persons, 2 buildings |
