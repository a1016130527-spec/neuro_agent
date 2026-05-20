from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest


SCRIPT_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "scripts"
LIB_DIR = SCRIPT_DIR / "lib"
for candidate in (str(LIB_DIR), str(SCRIPT_DIR)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

import nilearn_maps_roi_backend as maps_backend
from runtime_common import detect_atlas_representation


def _write_manifest(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in rows for key in row.keys()}))
        writer.writeheader()
        writer.writerows(rows)


def _write_nifti(path: Path, data: np.ndarray) -> None:
    nib.Nifti1Image(np.asarray(data, dtype=np.float32), np.eye(4)).to_filename(str(path))


def _write_maps_atlas(path: Path) -> Path:
    maps = np.zeros((4, 4, 4, 2), dtype=np.float32)
    maps[0, 0, 0, 0] = 1.0
    maps[0, 0, 1, 0] = 1.0
    maps[1, 1, 1, 1] = 1.0
    _write_nifti(path, maps)
    return path


def _write_maps_labels(path: Path) -> Path:
    path.write_text(
        json.dumps(
            {
                "atlas_name": "TinyMaps",
                "labels": ["MapA_Left", "MapB_Right"],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _write_label_atlas(path: Path) -> Path:
    atlas = np.zeros((4, 4, 4), dtype=np.float32)
    atlas[0, 0, 0] = 1
    atlas[0, 0, 1] = 1
    atlas[1, 1, 1] = 2
    _write_nifti(path, atlas)
    return path


def _write_label_labels(path: Path) -> Path:
    path.write_text(json.dumps({"atlas_name": "TinyLabels", "labels": ["Background", "RegionOne", "RegionTwo"]}, indent=2) + "\n", encoding="utf-8")
    return path


def test_detect_atlas_representation_distinguishes_maps_and_labels(tmp_path: Path) -> None:
    maps_path = _write_maps_atlas(tmp_path / "maps_atlas.nii.gz")
    labels_path = _write_label_atlas(tmp_path / "label_atlas.nii.gz")

    maps_info = detect_atlas_representation(maps_path)
    label_info = detect_atlas_representation(labels_path)

    assert maps_info["atlas_representation"] == "maps"
    assert label_info["atlas_representation"] == "labels"


def test_build_nilearn_maps_roi_summary_produces_contract_compatible_outputs(tmp_path: Path) -> None:
    input_data = np.zeros((4, 4, 4), dtype=np.float32)
    input_data[0, 0, 0] = -2.0
    input_data[0, 0, 1] = 1.0
    input_data[1, 1, 1] = 0.8
    input_path = tmp_path / "input.nii.gz"
    maps_path = tmp_path / "maps_atlas.nii.gz"
    labels_path = tmp_path / "maps_labels.json"
    _write_nifti(input_path, input_data)
    _write_maps_atlas(maps_path)
    _write_maps_labels(labels_path)

    summary = maps_backend.build_nilearn_maps_roi_summary(
        case_id="CASE_MAPS",
        input_path=str(input_path),
        atlas_path=str(maps_path),
        atlas_labels_path=str(labels_path),
        work_dir=tmp_path / "work",
        top_k=1,
        roi_mask_img_path=None,
        roi_maps_keep_masked_maps=False,
        roi_maps_resampling_policy="none",
        roi_use_abs_input_for_mean_abs=True,
    )

    assert summary["roi_rows"][0]["roi_name"] == "MapA_Left"
    assert summary["roi_rows"][0]["mean"] == pytest.approx(-0.5)
    assert summary["roi_rows"][0]["mean_abs"] == pytest.approx(1.5)
    assert summary["roi_rows"][0]["mean_abs"] != abs(summary["roi_rows"][0]["mean"])
    assert summary["roi_rows"][0]["max_abs"] == pytest.approx(2.0)
    assert [row["map_index"] for row in summary["full_roi_vector"]] == [0, 1]
    assert summary["full_roi_vector"][0]["roi_name"] == "MapA_Left"
    assert summary["full_roi_rows"][0]["map_index"] == 0
    assert Path(summary["audit"]["vector_label_order_path"]).exists()
    assert summary["audit"]["signal_extraction"]["mean_abs_signal_count"] == 2
