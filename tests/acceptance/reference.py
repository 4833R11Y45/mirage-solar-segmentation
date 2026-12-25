"""Reference implementation of the scores, written with numpy and scipy only and without any code of solar/.

test_scores.py compares scripts/evaluate.py with it, number by number.
"""

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import maximum_bipartite_matching

S8 = np.ones((3, 3), int)
BINS = [("lt8", 0, 8), ("8to16", 8, 16), ("16to32", 16, 32), ("ge32", 32, 10**9)]


def lab(mask):
    l, n = ndimage.label(mask, structure=S8)
    if n:
        area = np.bincount(l.ravel(), minlength=n + 1)
        keep = area >= 4; keep[0] = False
        lut = np.zeros(n + 1, int); lut[keep] = np.arange(1, keep.sum() + 1)
        l = lut[l]
    return l


def relabel(inst):
    a = np.bincount(inst.ravel()); keep = a >= 4; keep[0] = False
    lut = np.zeros(len(a), int); lut[keep] = np.arange(1, keep.sum() + 1)
    return lut[inst]


def match(g, p):
    ng, npd = int(g.max()), int(p.max())
    if not ng or not npd:
        return np.array([], int)
    c = sparse.coo_matrix((np.ones(g.size), (g.ravel(), p.ravel())), shape=(ng + 1, npd + 1)).tocsr()
    ag, ap = np.asarray(c.sum(1)).ravel(), np.asarray(c.sum(0)).ravel()
    c = c[1:, 1:].tocoo()
    ok = c.data / (ag[c.row + 1] + ap[c.col + 1] - c.data) >= 0.5
    if not ok.any():
        return np.array([], int)
    b = sparse.csr_matrix((np.ones(ok.sum()), (c.row[ok], c.col[ok])), shape=(ng, npd))
    res = maximum_bipartite_matching(b, perm_type='column')
    return np.nonzero(res >= 0)[0] + 1


def sides(l):
    return np.array([min(s[0].stop - s[0].start, s[1].stop - s[1].start) for s in ndimage.find_objects(l)], int)


def record(gt, pred, inst, vw, vh):
    gt, pred = gt[:vh, :vw], pred[:vh, :vw]
    tp = int((gt & pred).sum())
    r = dict(tp=tp, fp=int((pred & ~gt).sum()), fn=int((gt & ~pred).sum()), gt_px=int(gt.sum()), pred_px=int(pred.sum()))
    g = lab(gt); sd = sides(g); r['n_gt'] = len(sd)
    cc = lab(pred)
    own = cc if inst is None else relabel(inst[:vh, :vw])
    for name, l in (('inst', own), ('cc', cc)):
        m = match(g, l)
        r[f'{name}_n_pred'] = int(l.max()); r[f'{name}_tp'] = len(m)
        r[f'{name}_abs'] = abs(int(l.max()) - len(sd))
        for b, lo, hi in BINS:
            r[f'{name}_tp_{b}'] = int(((sd[m - 1] >= lo) & (sd[m - 1] < hi)).sum()) if len(m) else 0
    for b, lo, hi in BINS:
        r[f'n_gt_{b}'] = int(((sd >= lo) & (sd < hi)).sum())
    return r


def div(a, b):
    return None if b == 0 else float(a) / float(b)


def pix(tp, fp, fn):
    return dict(iou=div(tp, tp + fp + fn), precision=div(tp, tp + fp), recall=div(tp, tp + fn), f1=div(2 * tp, 2 * tp + fp + fn))


def presence(d, area):
    g = d.gt_px.values > 0; p = d.pred_px.values >= area
    tp = int((g & p).sum())
    return dict(precision=div(tp, p.sum()), recall=div(tp, g.sum()), f1=div(2 * tp, p.sum() + g.sum()),
                false_positive_rate=div((p & ~g).sum(), (~g).sum()))


def group(d, area):
    s = d.sum(numeric_only=True); pos = d[d.gt_px > 0]
    out = dict(n_images=len(d), n_positive=len(pos), pixel=pix(s.tp, s.fp, s.fn), presence=presence(d, area))
    out['pixel']['mean_image_iou_positive'] = float(np.mean([a / (a + b + c) for a, b, c in zip(pos.tp, pos.fp, pos.fn)])) if len(pos) else None
    for pre, name in (('inst', 'instance'), ('cc', 'instance_cc')):
        out[name] = dict(precision=div(s[f'{pre}_tp'], s[f'{pre}_n_pred']), recall=div(s[f'{pre}_tp'], s.n_gt),
                         f1=div(2 * s[f'{pre}_tp'], s[f'{pre}_n_pred'] + s.n_gt), count_mae=float(d[f'{pre}_abs'].mean()),
                         n_gt=int(s.n_gt), n_pred=int(s[f'{pre}_n_pred']),
                         recall_by_short_side={b: div(s[f'{pre}_tp_{b}'], s[f'n_gt_{b}']) for b, _, _ in BINS},
                         n_gt_by_short_side={b: int(s[f'n_gt_{b}']) for b, _, _ in BINS})
    return out


def mean_tree(t):
    if isinstance(t[0], dict):
        return {k: mean_tree([x[k] for x in t]) for k in t[0] if not k.startswith('n_')}
    return None if any(x is None for x in t) else float(np.mean(t))


def best_area(d):
    g = d.gt_px.values > 0; a = d.pred_px.values
    cand = sorted({1} | set(a[a > 0].tolist()))
    f = [2 * (g & (a >= t)).sum() / (g.sum() + (a >= t).sum()) for t in cand]
    return int(cand[int(np.argmax(np.array(f) >= max(f) - 1e-12))]), max(f)


def diff(a, b, path='', out=None):
    """(path, ref, harness) for leaves that differ."""
    out = [] if out is None else out
    if isinstance(a, dict):
        for k in a:
            diff(a[k], (b or {}).get(k, 'ABSENT'), f'{path}.{k}', out)
    elif a is None or b is None or isinstance(b, str):
        if a != b:
            out.append((path, a, b))
    elif abs(a - b) > 1e-9:
        out.append((path, a, b))
    return out


def leaves(a):
    return sum(leaves(v) for v in a.values()) if isinstance(a, dict) else 1
