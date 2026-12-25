"""solar512 access for the Mirage arms. test/test_full rows are only reachable through eval_rows(split)."""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from solar.eval.select import DATASET, WORK as PROJECT_WORK, image_path, select

ROOT = DATASET                 # env SOLAR512, else $SOLAR_WORK/solar512
WORK = PROJECT_WORK / "mirage"  # env SOLAR_WORK
PUBLISHED_CACT = WORK / "published/mirage.cact"
PUBLISHED_CKPT = WORK / "published/mirage.safetensors"
SOURCES = ("bdappv_google", "bdappv_ign", "bradbury")


def eval_rows(split, limit=None):
    """Usable rows of one split: the project's shared selection (drops suspect_negative and no_imagery).
    ``limit`` takes the same fixed subset as evaluate.py --limit."""
    return select(split, ROOT, limit)


def instances():
    """{sample_id: DataFrame of its instances}"""
    return dict(tuple(pd.read_csv(ROOT / "instances.csv", low_memory=False).groupby("sample_id")))


def image(row):
    return np.asarray(Image.open(image_path(ROOT, row.split, row.sample_id)).convert("RGB"))


def mask(row):
    return np.asarray(Image.open(ROOT / "masks" / row.split / f"{row.sample_id}.png")) > 0


def balanced(rows, per_source, seed, exclude=()):
    """per_source rows of each source, half with panels; deterministic. Takes what there is, with a warning, if a source
    has too few (a dataset built with --sample). BDAPPV sources never share an installation."""
    rows = rows[~rows.origin_id.isin(set(exclude)) | (rows.source == "bradbury")]
    taken, out = set(), []
    for n, source in enumerate(SOURCES):
        for panel in (True, False):
            pool = rows[(rows.source == source) & (rows.has_panel == panel)]
            if source != "bradbury":
                pool = pool[~pool.origin_id.isin(taken)]
            if len(pool) < per_source // 2:
                warnings.warn(f"{source}, panels {panel}: {len(pool)} rows instead of {per_source // 2}")
            pick = pool.sample(min(per_source // 2, len(pool)), random_state=seed + 10 * n + panel)
            if source != "bradbury":
                taken |= set(pick.origin_id)
            out.append(pick)
    return pd.concat(out).reset_index(drop=True)


def val_subsets():
    """The frozen (report 600, tune 300) val rows, listed by id so that dataset fixes cannot reshuffle them."""
    ids, val = json.loads(Path(__file__).with_name("val_subsets.json").read_text()), eval_rows("val").set_index("sample_id", drop=False)
    lost = sum(s not in val.index for k in ("report", "tune") for s in ids[k])
    if lost:
        report, tune = small_val_subsets(val.reset_index(drop=True))
        warnings.warn(f"{lost} of the {sum(map(len, ids.values()))} frozen val tiles are not in this dataset; using {len(report)} + {len(tune)} "
                      "of its own val tiles instead. The numbers cannot be compared with the published ones.")
        return report, tune
    return tuple(val.loc[ids[k]].reset_index(drop=True) for k in ("report", "tune"))


def small_val_subsets(val, seed=0):
    """(report, tune) for a dataset without the frozen tiles: per source and class a third for tune (at most 50), the rest for
    report (at most 100). No installation is in both; the Bradbury tiles may come from the same GeoTIFF."""
    val = val.sample(frac=1, random_state=seed)
    val = val[(val.source == "bradbury") | ~val.origin_id.duplicated()]
    groups = [g for _, g in val.groupby(["source", "has_panel"], sort=True)]
    cut = [min(50, max(1, len(g) // 3)) for g in groups]
    return (pd.concat([g[c:c + 100] for g, c in zip(groups, cut)]).reset_index(drop=True),
            pd.concat([g[:c] for g, c in zip(groups, cut)]).reset_index(drop=True))


def draw_val_subsets(seed=0):
    """(report: 600 rows, 200 per source; tune: 300 disjoint rows, 100 per source) from val.
    Bradbury halves come from different GeoTIFFs."""
    val = eval_rows("val")
    tiffs = np.array(sorted(val[val.source == "bradbury"].origin_id.unique()))
    rng = np.random.default_rng(seed)
    held = set(rng.permutation(tiffs)[: max(1, round(len(tiffs) / 3))])
    brad = val.source == "bradbury"
    report = balanced(val[~brad | ~val.origin_id.isin(held)], 200, seed)
    tune = balanced(val[(~brad & ~val.origin_id.isin(set(report.origin_id))) | (brad & val.origin_id.isin(held))], 100, seed + 100)
    assert not set(report.origin_id) & set(tune.origin_id)
    return report, tune
