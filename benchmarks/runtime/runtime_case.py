#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import os
from pathlib import Path


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def has_runtime_env() -> bool:
    return bool(_env("BENCH_INPUT_PATH"))


def load_case_from_env() -> dict:
    case_id = _env("BENCH_CASE_ID") or _env("BENCH_CASE_BASENAME")

    input_path = _env("BENCH_INPUT_PATH")
    atlas_path = _env("BENCH_ATLAS_PATH")
    atlas_labels_path = _env("BENCH_ATLAS_LABELS_PATH")
    query = _env("BENCH_QUERY")
    gold_path = _env("BENCH_GOLD_PATH")

    case = {
        "case_id": case_id,
        "id": case_id,
        "case_basename": case_id,
        "name": case_id,

        "input_path": input_path,
        "map_path": input_path,
        "image_path": input_path,
        "atlas_path": atlas_path,
        "atlas_labels_path": atlas_labels_path,
        "gold_path": gold_path,
        "query": query,
        "instruction": query,

        "baseline_profile": _env("BENCH_BASELINE_PROFILE"),
        "neuroagent_profile": _env("BENCH_NEUROAGENT_PROFILE"),

        "expected_branch": _env("BENCH_EXPECTED_BRANCH"),
        "expected_warning": _env("BENCH_EXPECTED_WARNING"),
        "expected_behavior": _env("BENCH_EXPECTED_BEHAVIOR"),

        "paths": {
            "input_path": input_path,
            "map_path": input_path,
            "image_path": input_path,
            "atlas_path": atlas_path,
            "atlas_labels_path": atlas_labels_path,
            "gold_path": gold_path,
        },
        "profiles": {
            "baseline": _env("BENCH_BASELINE_PROFILE"),
            "neuroagent": _env("BENCH_NEUROAGENT_PROFILE"),
        },
        "expectations": {
            "branch": _env("BENCH_EXPECTED_BRANCH"),
            "warning": _env("BENCH_EXPECTED_WARNING"),
            "behavior": _env("BENCH_EXPECTED_BEHAVIOR"),
        },
        "metadata": {
            "task_family": _env("BENCH_TASK_FAMILY"),
            "scenario_group": _env("BENCH_SCENARIO_GROUP"),
            "source_group": _env("BENCH_SOURCE_GROUP"),
            "carrier_group": _env("BENCH_CARRIER_GROUP"),
            "difficulty_group": _env("BENCH_DIFFICULTY_GROUP"),
            "split": _env("BENCH_SPLIT"),
            "dataset": _env("BENCH_DATASET"),
            "carrier": _env("BENCH_CARRIER"),
            "map_type": _env("BENCH_MAP_TYPE"),
        }
    }
    return case


def load_case(case_path: Path) -> dict:
    if has_runtime_env():
        return load_case_from_env()
    return json.loads(case_path.read_text(encoding="utf-8"))
