from __future__ import annotations

import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "scripts" / "lib"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import runtime_common


def test_build_stable_full_roi_rows_uses_roi_id_order() -> None:
    roi_rows = [
        {"roi_id": 3, "roi_name": "ROI_C", "canonical_label": "roi_c", "hemisphere": "right", "mean_abs": 0.9},
        {"roi_id": 1, "roi_name": "ROI_A", "canonical_label": "roi_a", "hemisphere": "left", "mean_abs": 0.5},
        {"roi_id": 2, "roi_name": "ROI_B", "canonical_label": "roi_b", "hemisphere": "left", "mean_abs": 0.7},
    ]

    full_rows = runtime_common.build_stable_full_roi_rows(roi_rows)
    vector = runtime_common.build_stable_roi_value_vector(roi_rows)
    label_order = runtime_common.build_full_roi_vector_label_order(roi_rows)

    assert [row["roi_id"] for row in full_rows] == [1, 2, 3]
    assert [row["roi_id"] for row in vector] == [1, 2, 3]
    assert [row["roi_id"] for row in label_order] == [1, 2, 3]
    assert [row["rank"] for row in full_rows] == [1, 2, 3]
