"""Download the published Mirage weights (.cact and full-precision .safetensors) into $SOLAR_WORK/mirage/published.

Uses cactus-compute's own downloader, which pins the Hugging Face commit and checks SHA-256. Run once; every other step then
passes explicit paths and needs no network."""
import os, sys
from pathlib import Path
os.environ["CACTUS_TELEMETRY"] = "0"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cactus.agent import fetch
from solar.mirage.data import PUBLISHED_CACT, PUBLISHED_CKPT
folder = PUBLISHED_CACT.parent; folder.mkdir(parents=True, exist_ok=True)
fetch.fetch_weights(fetch.MIRAGE, dest_dir=str(folder)); fetch.fetch_checkpoint(PUBLISHED_CKPT.name, str(folder), generation=fetch.MIRAGE)
for path in (PUBLISHED_CACT, PUBLISHED_CKPT):
    if not path.exists(): sys.exit(f"{path} is missing after the download; files there: {[p.name for p in folder.iterdir()]}")
    print(fetch._sha256(str(path)), path.stat().st_size, path)
