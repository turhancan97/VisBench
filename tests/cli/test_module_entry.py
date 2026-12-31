"""The ``python -m visbench`` entry point.

The console script and ``python -m`` must agree, including when several
environments are installed side by side.
"""

import subprocess
import sys
from pathlib import Path

import visbench

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_module_entry_version() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "visbench", "--version"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert visbench.__version__ in result.stdout
