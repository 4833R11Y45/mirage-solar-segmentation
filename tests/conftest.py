import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from solar.eval.select import REPO, setting  # noqa: E402

if setting("SOLAR_WORK") is None:  # a fresh clone: tests that start scripts need some folder; those that need data are skipped
    os.environ["SOLAR_WORK"] = str(REPO / "work")
