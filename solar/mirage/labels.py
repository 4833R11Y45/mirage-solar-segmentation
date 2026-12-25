"""Panel-only describe() answers built from the masks. No ground truth is invented: every field is a function of
the instance masks and the source's nominal ground sampling distance."""

NAME = "solar panel"
REASONING = "Looking for solar panels."            # short fixed trace: no CPU describe() in prepare(), fewer tokens at inference
GSD = {"bdappv_google": 0.0803, "bdappv_ign": 0.16, "bradbury": 0.30}      # metres per px at 512
SIZES = (("small", 10.0), ("medium", 30.0), ("large", float("inf")))       # m2 in the image plane
COUNT_CAP = 10


def size_class(area_px, source):
    m2 = area_px * GSD[source] ** 2
    return next(name for name, top in SIZES if m2 < top)


def count_label(n):
    return str(n) if n <= COUNT_CAP else f"more than {COUNT_CAP}"


def answer(row, inst):
    """inst: the sample's instance rows (or None). Instances of one size class share an entity id, as describe() does."""
    n = 0 if inst is None else len(inst)
    scene = {"solar panels": "present" if n else "none", "count": count_label(n)}
    objects = []
    if n:
        classes = [size_class(a, row.source) for a in inst.area_px]
        ids = {name: i for i, name in enumerate(dict.fromkeys(classes), 1)}
        for (x0, y0, x1, y1), c in zip(inst[["x0", "y0", "x1", "y1"]].to_numpy(float), classes):
            box = [round(v * 1000 / 512) for v in (x0, y0, x1, y1)]
            objects.append({"id": ids[c], "name": NAME, "bbox": box, "description": {"size": c}})
    return {"reasoning": REASONING, "scene": scene, "objects": objects}


def image_size_class(inst, source):
    """Class of the largest instance: the image-level size target."""
    return size_class(inst.area_px.max(), source)
