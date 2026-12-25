"""Folders from the environment and local.env, and the clear stop when none is set."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from solar.eval.select import REPO

CODE = "from solar.eval.select import WORK, DATASET, RAW; print(WORK, DATASET, RAW)"


@pytest.fixture
def copy(tmp_path):
    for name in ("__init__.py", "eval/__init__.py", "eval/select.py"):
        if (REPO / "solar" / name).exists():
            (tmp_path / "solar" / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(REPO / "solar" / name, tmp_path / "solar" / name)
    return tmp_path


def run(folder: Path, **env):
    clean = {k: v for k, v in os.environ.items() if k not in ("SOLAR_WORK", "SOLAR512", "SOLAR_RAW")}
    return subprocess.run([sys.executable, "-B", "-c", CODE], cwd=folder, env=clean | env, capture_output=True, text=True)


def test_stops_without_a_work_folder(copy):
    r = run(copy)
    assert r.returncode != 0 and "SOLAR_WORK is not set" in r.stderr and "Traceback" not in r.stderr


def test_local_env_and_environment(copy):
    (copy / "local.env").write_text('# comment\nSOLAR_WORK="/w"\n#SOLAR_RAW=/no\n')
    assert run(copy).stdout.split() == ["/w", "/w/solar512", str(copy)]
    assert run(copy, SOLAR_WORK="/e", SOLAR_RAW="/r", SOLAR512="/d").stdout.split() == ["/e", "/d", "/r"]


def test_example_file_loads_in_a_shell(copy):
    shutil.copy(REPO / "local.env.example", copy / "local.env")
    r = subprocess.run(["bash", "-c", "set -a; . ./local.env; set +a; echo $SOLAR_WORK"], cwd=copy, capture_output=True, text=True)
    assert r.stdout.strip() == "/path/to/work" and not r.stderr
