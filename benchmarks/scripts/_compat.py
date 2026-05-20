from __future__ import annotations

import runpy
import sys
from pathlib import Path


def dispatch(relative_target: str) -> None:
    target = Path(__file__).resolve().parents[1] / relative_target
    sys.argv[0] = str(target)
    runpy.run_path(str(target), run_name="__main__")
