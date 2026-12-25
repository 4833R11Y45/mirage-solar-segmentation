"""Latency of a Mirage arm in headless Chromium with the WebAssembly engine, on the CPU benchmark's tiles.

    mirage_bench_browser.py --arm mirage_ft --engine <folder with cactus.js and cactus.wasm>

The published browser engine is single-threaded, so there is no multi-threaded figure. The masks are compared with the native engine's.
Writes <root>/bench/browser__<arm>.json with the fields of bench_browser.py. The arm must use --rule all."""
import argparse, hashlib, json, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from scripts.bench_browser import mask_check, serve
from scripts.bench_cpu import MAX_BUSY, cpu_name, tile_list, versions, wait_idle
from solar.eval import contract
from solar.eval.select import DATASET, WORK
from solar.mirage.bench import factory
PAGE = Path(__file__).resolve().parents[1] / "solar" / "mirage" / "bench_browser.html"


def main():
    p = argparse.ArgumentParser(); p.add_argument("--arm", required=True); p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--root", type=Path, default=WORK); p.add_argument("--dataset", type=Path, default=DATASET); p.add_argument("--tiles", type=int, default=40)
    p.add_argument("--chromium", type=Path, default=os.environ.get("CHROMIUM")); p.add_argument("--timeout", type=float, default=1200)
    p.add_argument("--allow-load", action="store_true", help="measure on a busy machine; the result is marked unreliable")
    a = p.parse_args(); from playwright.sync_api import sync_playwright
    spec = contract.read_arm(a.arm, a.root)["predictor"]["kwargs"]; assert spec["rule"] == "all", "the page only knows --rule all"
    tiles = tile_list(a.root, a.dataset)[:a.tiles]; busy = wait_idle(0 if a.allow_load else 120)
    if busy > MAX_BUSY and not a.allow_load: sys.exit(f"{busy:.0f}% of the CPU is in use; other jobs would distort the timing (--allow-load overrides)")
    server = serve({"/bench.html": PAGE, "/model.cact": Path(spec["weights"]), "/job.json": json.dumps({"settings": spec["settings"], "min_score": spec["min_score"], "tiles": tiles}).encode()},
                   {"/engine/": a.engine, "/tiles/": a.dataset / "images" / "test"})
    result = {"arm": a.arm, "cpu_busy_percent_at_start": busy, "reliable": busy <= MAX_BUSY, "cpu": cpu_name(), "tiles": len(tiles),
              "versions": versions() | {"cactus.wasm sha256": hashlib.sha256((a.engine / "cactus.wasm").read_bytes()).hexdigest()}}
    try:
        with sync_playwright() as play:
            browser = play.chromium.launch(executable_path=str(a.chromium) if a.chromium else None); result["versions"]["chromium"] = browser.version
            page = browser.new_page(); page.goto(f"http://127.0.0.1:{server.server_address[1]}/bench.html")
            page.wait_for_function("window.result", timeout=a.timeout * 1000); r = page.evaluate("window.result"); browser.close()
    finally: server.shutdown()
    if "error" in r: sys.exit(r["error"])
    ms, masks = r.pop("ms"), r.pop("masks")
    result["threads_1"] = r | {"median_ms": float(np.median(ms)), "p90_ms": float(np.percentile(ms, 90)), "per_tile_ms": [round(v, 1) for v in ms]}
    result["mask_check"] = mask_check(factory(threads=4, **spec), masks, tiles, a.dataset)
    contract.write_json(a.root / "bench" / f"browser__{a.arm}.json", result)
    print(json.dumps({"busy": busy, "median_ms": result["threads_1"]["median_ms"], "p90_ms": result["threads_1"]["p90_ms"], "load_ms": r["load_ms"], "mask_check": result["mask_check"]}))


if __name__ == "__main__":
    main()
