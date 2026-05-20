#!/usr/bin/env python3
from pathlib import Path
import runpy
import sys

run_dir = Path(__file__).resolve().parents[1] / "run"
sys.path.insert(0, str(run_dir))
runpy.run_path(str(run_dir / "run_lateralization_multi_baseline_compare.py"), run_name="__main__")
