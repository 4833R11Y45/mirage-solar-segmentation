"""Turn a Mirage describe() answer (mask_format="bitmap") into panel instances and a semantic mask."""
import re

import numpy as np

# Fixed vocabulary, chosen on val only (see arm.json). An object is a panel when its name matches.
SOLAR_NAME = re.compile(r"solar|photovoltaic|\bpv\b", re.I)


def rle_to_mask(rle):
    """Engine bitmap: uncompressed column-major runs at image size, starting with a background run."""
    height, width = rle["size"]
    counts = np.asarray(rle["counts"], np.int64)
    if counts.sum() != height * width:
        raise ValueError(f"RLE covers {counts.sum()} pixels, expected {height * width}")
    return np.repeat(np.arange(len(counts)) % 2, counts).astype(bool).reshape((height, width), order="F")


def dedupe(objects):
    """The decoder may reference one detection from several entities; keep the first of each box."""
    seen, out = set(), []
    for o in objects:
        key = tuple(o.get("bbox") or ())
        if key and key not in seen:
            seen.add(key)
            out.append(o)
    return out


def select(result, rule="names", min_score=0.0):
    """Objects counted as panels. rule="names": name matches SOLAR_NAME; rule="all": every object."""
    objects = [o for o in result.get("objects") or [] if o.get("bbox") and o.get("mask") and o["score"] >= min_score]
    if rule == "names":
        objects = [o for o in objects if SOLAR_NAME.search(str(o.get("name", "")))]
    return sorted(dedupe(objects), key=lambda o: -o["score"])


def to_maps(objects, height, width):
    """(semantic bool, instance uint16, records); on overlaps the higher score wins."""
    instance = np.zeros((height, width), np.uint16)
    records = []
    for k, o in enumerate(objects, 1):
        mask = rle_to_mask(o["mask"])
        if mask.shape != (height, width):
            raise ValueError(f"mask {mask.shape} for a {(height, width)} image")
        instance[mask & (instance == 0)] = k
        x0, y0, x1, y1 = o["bbox"]
        records.append({"k": k, "score": o["score"],
                        "bbox": [round(x0 * width / 1000, 2), round(y0 * height / 1000, 2),
                                 round(x1 * width / 1000, 2), round(y1 * height / 1000, 2)]})
    return instance > 0, instance, records


def slim(result):
    """The raw answer without mask payloads, for meta.jsonl."""
    out = dict(result)
    out["objects"] = [{k: v for k, v in o.items() if k != "mask"} for o in result.get("objects") or []]
    return out
