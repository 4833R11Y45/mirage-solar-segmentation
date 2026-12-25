"""Draw raw Bradbury polygons on 4x enlarged crops, bypassing the mask pipeline."""

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.data.bradbury import CITIES, PIXEL_CENTRE, list_images, load_polygons, read_image  # noqa: E402
from solar.data.common import write_png  # noqa: E402

CROP, SCALE = 128, 4


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True, help="dataset folder; files go to its qa/")
    qa = ap.parse_args().out.expanduser() / "qa"
    qa.mkdir(parents=True, exist_ok=True)
    polys, _ = load_polygons()
    images = list_images()
    for city in CITIES:
        rng = random.Random(1)
        cells = []
        for name in rng.sample(sorted(n for n in polys if images[n] == city), 3):
            img = read_image(name, city)
            h, w = img.shape[:2]
            cx, cy = rng.choice(polys[name]).xy.mean(0).astype(int)
            x0, y0 = int(np.clip(cx - CROP // 2, 0, w - CROP)), int(np.clip(cy - CROP // 2, 0, h - CROP))
            crop = img[y0 : y0 + CROP, x0 : x0 + CROP].repeat(SCALE, 0).repeat(SCALE, 1).copy()
            plain = crop.copy()
            for p in polys[name]:
                # Index coordinate i (pixel centre) lands at (i + 0.5) * SCALE - 0.5 after enlargement.
                pts = (p.xy - PIXEL_CENTRE - (x0, y0) + 0.5) * SCALE - 0.5
                cv2.polylines(crop, [np.rint(pts).astype(np.int32)], True, (255, 0, 0), 1)
            cv2.putText(crop, f"{name} x{x0} y{y0}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            cells.append(np.vstack([plain, crop]))
        write_png(qa / f"bradbury_polygons_{city}.png", np.hstack(cells))


if __name__ == "__main__":
    main()
