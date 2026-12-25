"""Local side: the prediction folder (same layout as scripts/mirage_predict.py), resuming, checks and cost."""
import fcntl
import importlib.util
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

# USD per second, modal.com/pricing read 2026-12-25. CPU is per physical core, memory per GiB.
CPU_PRICE, MEM_PRICE = 0.0000131, 0.00000222


REGION_FACTOR = {"": 1.0, "us": 1.15, "eu": 1.15, "ap": 1.15}


def rate(cores, memory_gib, region=""):
    return (cores * CPU_PRICE + memory_gib * MEM_PRICE) * REGION_FACTOR[region]


def local_predictor():
    path = Path(__file__).resolve().parents[2] / "scripts/mirage_predict.py"
    spec = importlib.util.spec_from_file_location("mirage_predict", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def arm_info(weights, sha256, settings, rule, min_score, threads, note, kernels, vendor):
    """arm.json with the keys of scripts/mirage_predict.py; the benchmark predictor entry points at the local weights file."""
    import cactus
    from cactus.agent import fetch
    from solar.mirage.decode import SOLAR_NAME
    path, size = str(Path(weights).resolve()), os.path.getsize(weights)
    return {"model": "Cactus-Compute Mirage", "weights": path, "size_bytes": size, "file_bytes": size,
            "parameters": local_predictor().parameters(weights), "weights_sha256": sha256,
            "runtime": f"native cactus engine {fetch.ENGINE_VERSION} (CPU), cactus-compute {cactus.__version__}", "threads": threads,
            "settings": settings, "defaults_used": "conf 0.3 when absent, all sections, language en",
            "mask_rule": {"rule": rule, "name_regex": SOLAR_NAME.pattern if rule == "names" else None, "min_score": min_score,
                          "definition": "union of bitmap masks of selected objects after dropping repeated boxes; higher score wins instance overlaps"},
            "predictor": {"factory": "solar.mirage.bench:factory",
                          "kwargs": {"weights": path, "settings": settings, "rule": rule, "min_score": min_score}},
            "selection": note, "where": "modal_cpu", "kernels": kernels, "cpu_vendor": vendor,
            "latency": "latency_ms was measured in Modal CPU containers: not a benchmark timing"}


class Folder:
    """<out>/<arm>/<split>. A row is done when meta.jsonl has its line; its PNGs are written before the line."""

    def __init__(self, out, arm, split, info):
        self.arm, self.path = Path(out) / arm, Path(out) / arm / split
        self.path.mkdir(parents=True, exist_ok=True)
        self.lock = open(self.path / ".lock", "w")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"another process is collecting into {self.path}") from None
        saved = self.arm / "arm.json"
        if saved.exists():
            old = json.loads(saved.read_text())
            for key in ("weights_sha256", "settings", "mask_rule", "where", "kernels", "cpu_vendor"):
                if old.get(key) != info[key]:
                    raise SystemExit(f"{saved} has a different {key}; use another --arm or --out")
        else:
            _write(saved, json.dumps(info, indent=1).encode())
        self.meta = self.path / "meta.jsonl"
        self.done = self._repair()

    def _repair(self):
        """Keep the first complete line of each row whose mask exists; a killed run can leave half a line."""
        lines = {}
        for line in self.meta.read_text().split("\n") if self.meta.exists() else []:
            try:
                sample_id = json.loads(line)["sample_id"]
            except ValueError:
                continue
            if (self.path / f"{sample_id}.png").exists():
                lines.setdefault(sample_id, line)
        _write(self.meta, "".join(line + "\n" for line in lines.values()).encode())
        return set(lines)

    def add(self, rows):
        with open(self.meta, "a") as meta:
            for sample_id, mask, instance, line in rows:
                if sample_id in self.done:
                    continue
                _write(self.path / f"{sample_id}.png", mask)
                if instance:
                    _write(self.path / f"{sample_id}.inst.png", instance)
                meta.write(line + "\n")
                meta.flush()
                self.done.add(sample_id)

    def problems(self, expected):
        """Every expected row needs one mask and exactly one meta line, and an instance map exactly when it has instances."""
        lines = [json.loads(line) for line in self.meta.read_text().split("\n") if line]
        count, files = Counter(m["sample_id"] for m in lines), set(os.listdir(self.path))
        return {"no meta line": [i for i in expected if not count[i]],
                "several meta lines": [i for i, n in count.items() if n > 1],
                "no mask": [i for i in expected if f"{i}.png" not in files],
                "instance map mismatch": [m["sample_id"] for m in lines if bool(m["instances"]) != (f"{m['sample_id']}.inst.png" in files)]}


def _write(path, data):
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def usage(calls, cores, memory_gib, region, idle_s):
    """Cost of the finished calls: each container from its first import to its last result plus the idle window.
    Image start-up before the import and calls that failed are not in here; the billing report has them."""
    spans, rejected = defaultdict(list), [c for c in calls if c.get("rejected")]
    for c in calls:
        spans[c["container"]].append(c)
    calls = [c for c in calls if not c.get("rejected")]
    seconds = sum(max(c["ended"] for c in s) - min(c["boot"] for c in s) + idle_s for s in spans.values())
    images = sum(c["n"] for c in calls)
    busy = sum(c["ended"] - c["began"] for c in calls)
    usd = seconds * rate(cores, memory_gib, region)
    return {"images": images, "containers": len(spans), "rejected_containers": len(rejected), "container_seconds": round(seconds),
            "core_seconds": round(seconds * cores), "usd": round(usd, 4), "usd_per_1000_images": round(1000 * usd / max(1, images), 4),
            "images_per_core_second": round(images / max(1e-9, cores * (busy - sum(c["load_s"] for c in calls))), 4),
            "cpu_threads_busy": round(sum(c["cpu_s"] for c in calls) / max(1e-9, busy), 2),
            "load_s_mean": round(sum(c["load_s"] for c in calls) / max(1, len(calls)), 1), "cpus": dict(Counter(c["cpu"] for c in calls)),
            "glibc": dict(Counter(c["glibc"] for c in calls))}
