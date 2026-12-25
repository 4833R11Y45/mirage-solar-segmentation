"""Per-image counts and the metrics derived from them. NumPy and OpenCV only.

Everything reported is a function of the per-image records of ``image_record``, so the
bootstrap and the paired comparison of arms use the same numbers as the headline table.
A ratio with denominator zero is ``None``. In a group without any positive ground truth, IoU, precision,
recall and F1 are all ``None``: they would otherwise be 0 or undefined depending on a single false pixel.
The macro mean is ``None`` if any source's value is.
"""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

from solar.data.labels import MIN_INSTANCE_PX
from solar.eval.select import SOURCES

IOU_MATCH = 0.5
SIZE_BINS = (("lt8", 0, 8), ("8to16", 8, 16), ("16to32", 16, 32), ("ge32", 32, 10**9))  # short side, [lo, hi)


# --- one image ---


def components(mask: np.ndarray, min_px: int = MIN_INSTANCE_PX) -> np.ndarray:
    """8-connected components with at least ``min_px`` pixels, labelled 1..n (rule of instances.csv)."""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return _relabel(labels, stats[:, cv2.CC_STAT_AREA], min_px)


def clean_labels(inst: np.ndarray, min_px: int = MIN_INSTANCE_PX) -> np.ndarray:
    """Instance map relabelled 1..n, without instances under ``min_px`` pixels."""
    return _relabel(inst, np.bincount(inst.ravel()), min_px)


def _relabel(labels, area, min_px):
    keep = np.asarray(area) >= min_px
    keep[0] = False
    lut = np.zeros(len(keep), np.int32)
    lut[keep] = np.arange(1, keep.sum() + 1)
    return lut[labels]


def match_instances(gt: np.ndarray, pred: np.ndarray, threshold: float = IOU_MATCH) -> list[tuple[int, int, float]]:
    """Greedy one-to-one matches (gt label, pred label, IoU), best IoU first, IoU >= threshold."""
    both = (gt > 0) & (pred > 0)
    if not both.any():
        return []
    width = int(pred.max()) + 1
    codes, inter = np.unique(gt[both].astype(np.int64) * width + pred[both], return_counts=True)
    g, p = codes // width, codes % width
    iou = inter / (np.bincount(gt.ravel())[g] + np.bincount(pred.ravel())[p] - inter)
    used_g, used_p, out = set(), set(), []
    for i in np.lexsort((p, g, -iou)):
        if iou[i] >= threshold and g[i] not in used_g and p[i] not in used_p:
            used_g.add(g[i])
            used_p.add(p[i])
            out.append((int(g[i]), int(p[i]), float(iou[i])))
    return out


def short_sides(labels: np.ndarray) -> np.ndarray:
    """Bounding-box short side of labels 1..n."""
    sides = []
    for k in range(1, int(labels.max()) + 1):
        x, y, w, h = cv2.boundingRect((labels == k).astype(np.uint8))
        sides.append(min(w, h))
    return np.array(sides, dtype=int)


def image_record(gt: np.ndarray, pred: np.ndarray, inst: np.ndarray | None, valid_w: int, valid_h: int) -> dict:
    """Counts for one tile. Pixels outside the valid extent are ignored.

    Instance columns come in two variants: ``inst_*`` uses the model's own instance map if it
    has one, ``cc_*`` always uses connected components of the semantic mask.
    """
    gt, pred = gt[:valid_h, :valid_w], pred[:valid_h, :valid_w]
    tp = int((gt & pred).sum())
    gt_px, pred_px = int(gt.sum()), int(pred.sum())
    rec = {"tp": tp, "fp": pred_px - tp, "fn": gt_px - tp, "tn": gt.size - pred_px - gt_px + tp,
           "gt_px": gt_px, "pred_px": pred_px}
    gt_lab = components(gt)
    sides = short_sides(gt_lab)
    rec["n_gt"] = len(sides)
    for name, lo, hi in SIZE_BINS:
        rec[f"n_gt_{name}"] = int(((sides >= lo) & (sides < hi)).sum())
    cc = components(pred)
    own = cc if inst is None else clean_labels(inst[:valid_h, :valid_w])
    for prefix, lab in (("inst", own), ("cc", cc)):
        matched = np.array([g for g, _, _ in match_instances(gt_lab, lab)], dtype=int)
        rec[f"{prefix}_n_pred"] = int(lab.max())
        rec[f"{prefix}_tp"] = len(matched)
        rec[f"{prefix}_abs_err"] = abs(rec[f"{prefix}_n_pred"] - rec["n_gt"])
        s = sides[matched - 1] if len(matched) else np.array([], int)
        for name, lo, hi in SIZE_BINS:
            rec[f"{prefix}_tp_{name}"] = int(((s >= lo) & (s < hi)).sum())
    rec["inst_differs_from_mask"] = int(inst is not None and ((inst[:valid_h, :valid_w] > 0) != pred).any())
    return rec


# --- many images ---


def ratio(a, b):
    return None if b == 0 else float(a / b)


def pixel_metrics(s) -> dict:
    tp, fp, fn = s["tp"], s["fp"], s["fn"]
    if tp + fn == 0:
        return dict.fromkeys(("iou", "precision", "recall", "f1"))
    return {"iou": ratio(tp, tp + fp + fn), "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn)}


def detection_metrics(tp, n_pred, n_gt) -> dict:
    if n_gt == 0:
        return dict.fromkeys(("precision", "recall", "f1"))
    return {"precision": ratio(tp, n_pred), "recall": ratio(tp, n_gt), "f1": ratio(2 * tp, n_pred + n_gt)}


def presence_metrics(df: pd.DataFrame, min_area: int) -> dict:
    gt, pred = (df["gt_px"] > 0).to_numpy(), (df["pred_px"] >= min_area).to_numpy()
    m = detection_metrics(int((gt & pred).sum()), int(pred.sum()), int(gt.sum()))
    return m | {"false_positive_rate": ratio(int((~gt & pred).sum()), int((~gt).sum()))}


def group_metrics(df: pd.DataFrame, min_area: int) -> dict:
    s = df.sum(numeric_only=True)
    pos = df[df["gt_px"] > 0]
    out = {
        "n_images": len(df), "n_positive": len(pos),
        "pixel": pixel_metrics(s) | {
            "mean_image_iou_positive": float((pos.tp / (pos.tp + pos.fp + pos.fn)).mean()) if len(pos) else None},
        "presence": presence_metrics(df, min_area),
    }
    for prefix, name in (("inst", "instance"), ("cc", "instance_cc")):
        out[name] = detection_metrics(s[f"{prefix}_tp"], s[f"{prefix}_n_pred"], s["n_gt"]) | {
            "count_mae": float(df[f"{prefix}_abs_err"].mean()),
            "n_gt": int(s["n_gt"]), "n_pred": int(s[f"{prefix}_n_pred"]),
            "recall_by_short_side": {b: ratio(s[f"{prefix}_tp_{b}"], s[f"n_gt_{b}"]) for b, _, _ in SIZE_BINS},
            "n_gt_by_short_side": {b: int(s[f"n_gt_{b}"]) for b, _, _ in SIZE_BINS},
        }
    return out


def mean_tree(trees: list):
    """Element-wise mean of equally shaped nested dicts; ``None`` if any value is ``None``. Counts are dropped."""
    if isinstance(trees[0], dict):
        return {k: mean_tree([t[k] for t in trees]) for k in trees[0] if not k.startswith("n_")}
    return None if any(t is None for t in trees) else float(np.mean(trees))


def summarise(df: pd.DataFrame, min_area: int) -> dict:
    """``micro`` over all images, ``by_source``, and ``macro`` = mean over the sources present."""
    present = [s for s in SOURCES if (df["source"] == s).any()]
    by_source = {s: group_metrics(df[df["source"] == s], min_area) for s in present}
    return {"micro": group_metrics(df, min_area), "macro": mean_tree(list(by_source.values())),
            "macro_sources": present, "by_source": by_source}


def best_min_area(df: pd.DataFrame) -> tuple[int, float]:
    """Predicted-area threshold with the best image-level F1 (smallest one on ties). Validation data only."""
    gt = (df["gt_px"] > 0).to_numpy()
    if not gt.any():
        raise ValueError("cannot choose a presence threshold without positive images")
    area = df["pred_px"].to_numpy()
    best = (1, -1.0)
    for t in sorted({1} | set((np.unique(area[area > 0])).tolist())):
        pred = area >= t
        f1 = 2 * (gt & pred).sum() / (gt.sum() + pred.sum())
        if f1 > best[1] + 1e-12:
            best = (int(t), float(f1))
    return best


# --- bootstrap ---

BOOT_METRICS = ("micro_iou", "micro_f1", "macro_iou", "macro_f1", "micro_instance_f1",
                *(f"{s}_iou" for s in SOURCES), *(f"{s}_f1" for s in SOURCES))


def bootstrap(df: pd.DataFrame, draws: int = 1000, seed: int = 0, cluster: str | None = None) -> dict[str, np.ndarray]:
    """Bootstrap samples of the headline metrics.

    Resamples images, or whole groups of images sharing ``cluster`` (``origin_id``: the tiles
    of one GeoTIFF, or the Google and IGN photo of one installation, are not independent).
    The draws depend only on ``seed`` and the rows, so two arms on the same rows are paired.
    """
    df = df.sort_values("sample_id")
    cols = ["tp", "fp", "fn", "inst_tp", "inst_n_pred", "n_gt"]
    data = np.concatenate([df[cols].to_numpy(float) * (df["source"] == s).to_numpy()[:, None] for s in SOURCES], 1)
    if cluster is not None:
        codes, _ = pd.factorize(df[cluster])
        grouped = np.zeros((codes.max() + 1, data.shape[1]))
        np.add.at(grouped, codes, data)
        data = grouped
    n = len(data)
    rng = np.random.default_rng(seed)
    sums = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) @ data for _ in range(draws)])
    sums = sums.reshape(draws, len(SOURCES), len(cols))
    present = [i for i, s in enumerate(SOURCES) if (df["source"] == s).any()]
    with np.errstate(invalid="ignore", divide="ignore"):
        tp, fp, fn = (sums[:, :, i] for i in range(3))
        fp = np.where(tp + fn == 0, np.nan, fp)  # no positives drawn: undefined, as in pixel_metrics
        iou, f1 = tp / (tp + fp + fn), 2 * tp / (2 * tp + fp + fn)
        t = sums.sum(1)
        out = {
            "micro_iou": t[:, 0] / (t[:, 0] + t[:, 1] + t[:, 2]),
            "micro_f1": 2 * t[:, 0] / (2 * t[:, 0] + t[:, 1] + t[:, 2]),
            "macro_iou": iou[:, present].mean(1), "macro_f1": f1[:, present].mean(1),
            "micro_instance_f1": 2 * t[:, 3] / (t[:, 4] + t[:, 5]),
        }
    for i in present:
        out[f"{SOURCES[i]}_iou"], out[f"{SOURCES[i]}_f1"] = iou[:, i], f1[:, i]
    return out


def interval(samples: np.ndarray, level: float = 0.95) -> list[float] | None:
    samples = samples[np.isfinite(samples)]
    if len(samples) == 0:
        return None
    tail = 50 * (1 - level)
    return [float(v) for v in np.percentile(samples, [tail, 100 - tail])]
