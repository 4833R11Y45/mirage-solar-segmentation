"""Latency of an ONNX arm in headless Chromium with onnxruntime-web (WASM), on the CPU benchmark's tiles.

    bench_browser.py --arm segformer_b0_ft_onnx_int8 [--arm ...]

Needs the onnxruntime-web dist folder (``--ort``): `npm pack onnxruntime-web@1.31.1`, unpacked into
work/web_ort, or npm install it anywhere. Needs Chromium: `playwright install --with-deps chromium`.
Pages are served with COOP/COEP headers, so the page is cross-origin isolated and WASM threads work.
The masks are compared with those of the Python ONNX Runtime on the same tiles.
"""

from __future__ import annotations

import argparse
import base64
import http.server
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.bench_cpu import MAX_BUSY, cpu_name, tile_list, versions, wait_idle  # noqa: E402
from solar.baselines.data import read_rgb  # noqa: E402
from solar.baselines.runtime import make  # noqa: E402
from solar.eval import contract  # noqa: E402
from solar.eval.select import DATASET, WORK, image_path  # noqa: E402

PAGE = Path(__file__).resolve().parents[1] / "web" / "bench_onnx.html"


def serve(files: dict, folders: dict[str, Path]) -> http.server.ThreadingHTTPServer:
    """Serve exact paths from ``files`` (bytes or Path) and whole folders by prefix."""
    types = {".html": "text/html", ".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm",
             ".json": "application/json", ".png": "image/png"}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?")[0]
            body = files.get(path)
            if body is None:
                for prefix, folder in folders.items():
                    name = path[len(prefix):]
                    if path.startswith(prefix) and "/" not in name and (folder / name).is_file():
                        body = folder / name
            if body is None:
                return self.send_error(404)
            data = body.read_bytes() if isinstance(body, Path) else body
            self.send_response(200)
            self.send_header("Content-Type", types.get(Path(path).suffix, "application/octet-stream"))
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def mask_check(predict, web_masks: list[str], tiles: list[str], dataset: Path) -> dict:
    """Browser masks against native ONNX Runtime masks, and pixel F1 of both against the ground truth.

    The accuracy tables come from native runs. They describe the browser only if these agree.
    """
    union = differing = 0
    counts = np.zeros((2, 2), int)  # native, web: true positives, predicted + ground-truth pixels
    for tile, packed in zip(tiles, web_masks):
        web = np.unpackbits(np.frombuffer(base64.b64decode(packed), np.uint8)).reshape(512, 512) > 0
        native = predict(read_rgb(image_path(dataset, "test", tile)))
        gt = contract.read_mask(dataset / "masks" / "test" / f"{tile}.png")
        differing += int((web != native).sum())
        union += int((web | native).sum())
        for i, m in enumerate((native, web)):
            counts[i] += (int((m & gt).sum()), int(m.sum() + gt.sum()))
    f1 = [float(2 * tp / total) if total else None for tp, total in counts]
    return {"tiles": len(tiles), "differing_pixels": differing, "iou_web_vs_native": 1 - differing / union if union else None,
            "f1_native": f1[0], "f1_web": f1[1]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--root", type=Path, default=WORK)
    ap.add_argument("--dataset", type=Path, default=DATASET)
    ap.add_argument("--tiles", type=int, default=100)
    ap.add_argument("--ort", type=Path, default=WORK / "web_ort" / "package" / "dist")
    ap.add_argument("--chromium", type=Path, default=os.environ.get("CHROMIUM"), help="browser to use; default $CHROMIUM, else the one from `playwright install chromium`")
    ap.add_argument("--threads", type=int, default=min(4, os.cpu_count() or 1), help="for the multi-threaded run")
    ap.add_argument("--timeout", type=float, default=1200, help="seconds per run")
    ap.add_argument("--allow-load", action="store_true")
    args = ap.parse_args()
    from playwright.sync_api import sync_playwright

    if not (args.ort / "ort.wasm.min.js").exists():
        sys.exit(f"onnxruntime-web is not in {args.ort}; see the top of this file")
    tiles = tile_list(args.root, args.dataset)[: args.tiles]
    for arm in args.arm:
        busy = wait_idle(0 if args.allow_load else 120)
        if busy > MAX_BUSY and not args.allow_load:
            sys.exit(f"{busy:.0f}% of the CPU is in use (--allow-load overrides)")
        spec = contract.read_arm(arm, args.root)["predictor"]["kwargs"]
        if not spec["weights"].endswith(".onnx"):
            sys.exit(f"{arm} is not an ONNX arm")
        result = {"arm": arm, "cpu_busy_percent_at_start": busy, "reliable": busy <= MAX_BUSY, "cpu": cpu_name(), "tiles": len(tiles),
                  "versions": versions() | {"onnxruntime-web": json.loads((args.ort.parent / "package.json").read_text())["version"]}}
        job = json.dumps({"kind": spec["kind"], "threshold": spec["threshold"], "tiles": tiles}).encode()
        server = serve({"/bench.html": PAGE, "/job.json": job, "/model.onnx": Path(spec["weights"])},
                       {"/ort/": args.ort, "/tiles/": args.dataset / "images" / "test"})
        try:
            with sync_playwright() as p:
                for key, n in (("threads_1", 1), ("threads_multi", args.threads)):
                    browser = p.chromium.launch(executable_path=str(args.chromium) if args.chromium else None)
                    result["versions"]["chromium"] = browser.version
                    page, messages = browser.new_page(), []
                    page.on("console", lambda m: messages.append(m.text[:300]))
                    page.on("pageerror", lambda e: messages.append(str(e)[:300]))
                    page.goto(f"http://127.0.0.1:{server.server_address[1]}/bench.html?threads={n}")
                    page.wait_for_function("window.result", timeout=args.timeout * 1000)
                    r = page.evaluate("window.result")
                    browser.close()
                    if "error" in r:
                        sys.exit(f"{arm}, {n} threads: {r['error']}\n" + "\n".join(messages))
                    if not r["isolated"]:
                        sys.exit("page is not cross-origin isolated, threads would silently be off")
                    ms, web_masks = r.pop("ms"), r.pop("masks")
                    result[key] = r | {"median_ms": float(np.median(ms)), "p90_ms": float(np.percentile(ms, 90)),
                                       "per_tile_ms": [round(v, 1) for v in ms], "console": messages[:5]}
        finally:
            server.shutdown()
        result["mask_check"] = mask_check(make(threads=1, **spec), web_masks, tiles, args.dataset)
        contract.write_json(args.root / "bench" / f"browser__{arm}.json", result)
        print(json.dumps({"arm": arm, "busy": busy, "at": time.strftime("%F %T"), "mask_check": result["mask_check"],
                          **{k: {m: round(result[k][m], 1) for m in ("median_ms", "p90_ms", "load_ms")} for k in ("threads_1", "threads_multi")}}), flush=True)


if __name__ == "__main__":
    main()
