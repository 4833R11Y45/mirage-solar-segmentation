"""Predictor for scripts/bench_cpu.py: RGB uint8 array -> bool mask, with the arm's own settings."""


def factory(weights, settings, rule="names", min_score=0.0, threads=4):
    import os
    os.environ["CACTUS_TELEMETRY"] = "0"
    import cactus
    from cactus.agent import runtime
    from .decode import select, to_maps
    runtime.set_threads(threads)  # must precede the model
    model = cactus.Mirage(weights=weights)
    return lambda rgb: to_maps(select(model.describe(rgb, **settings), rule, min_score), *rgb.shape[:2])[0]
