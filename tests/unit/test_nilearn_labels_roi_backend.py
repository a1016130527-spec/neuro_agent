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

import nilearn_labels_roi_backend as labels_backend
import run_human_typical_baseline as baseline_runner
from runtime_common import detect_atlas_representation


REAL_ATLAS_IMAGE = Path("/home/zbr/neuro_agent/benchmarks/assets/atlases/schaefer_2018/schaefer_100_7net_2mm/atlas.nii.gz")
REAL_ATLAS_LABELS = Path("/home/zbr/neuro_agent/benchmarks/assets/atlases/schaefer_2018/schaefer_100_7net_2mm/labels.json")
REAL_INPUT = Path("/home/zbr/neuro_agent/benchmarks/assets/public/neurovault/raw/ROI_DEV_001.nii.gz")


def _write_manifest(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in rows for key in row.keys()}))
        writer.writeheader()
        writer.writerows(rows)


def _write_nifti(path: Path, data: np.ndarray) -> None:
    nib.Nifti1Image(np.asarray(data, dtype=np.float32), np.eye(4)).to_filename(str(path))


def _write_label_atlas(path: Path) -> Path:
    atlas = np.zeros((4, 4, 4), dtype=np.float32)
    atlas[0, 0, 0] = 1
    atlas[0, 0, 1] = 1
    atlas[1, 1, 1] = 2
    _write_nifti(path, atlas)
    return path


def _write_label_labels(path: Path) -> Path:
    path.write_text(json.dumps({"atlas_name": "TinyLabels", "labels": ["Background", "RegionOne_Left", "RegionTwo_Right"]}, indent=2) + "\n", encoding="utf-8")
    return path


def _write_maps_atlas(path: Path) -> Path:
    atlas = np.zeros((4, 4, 4, 2), dtype=np.float32)
    atlas[0, 0, 0, 0] = 1.0
    atlas[1, 1, 1, 1] = 1.0
    _write_nifti(path, atlas)
    return path


def test_build_nilearn_labels_roi_summary_preserves_contract_and_stats(tmp_path: Path) -> None:
    input_data = np.zeros((4, 4, 4), dtype=np.float32)
    input_data[0, 0, 0] = -2.0
    input_data[0, 0, 1] = 1.0
    input_data[1, 1, 1] = 0.8
    input_path = tmp_path / "input.nii.gz"
    atlas_path = tmp_path / "label_atlas.nii.gz"
    labels_path = tmp_path / "labels.json"
    _write_nifti(input_path, input_data)
    _write_label_atlas(atlas_path)
    _write_label_labels(labels_path)

    summary = labels_backend.build_nilearn_labels_roi_summary(
        case_id="CASE_LABELS",
        input_path=str(input_path),
        atlas_path=str(atlas_path),
        labels_path=str(labels_path),
        work_dir=tmp_path / "work",
        top_k=1,
        roi_mask_img_path=None,
        roi_labels_resampling_policy="none",
        roi_use_abs_input_for_mean_abs=True,
        threshold_policy="fixed",
        threshold_value=1.0,
    )

    top = summary["roi_rows"][0]
    assert top["roi_name"] == "RegionOne_Left"
    assert top["mean"] == pytest.approx(-0.5)
    assert top["mean_abs"] == pytest.approx(1.5)
    assert top["mean_abs"] != abs(top["mean"])
    assert top["max_abs"] == pytest.approx(2.0)
    assert top["active_voxel_fraction"] == pytest.approx(1.0)
    assert top["mean_abs_state"] == "exact_abs_input_extraction"
    assert top["max_abs_state"] == "exact_label_domain"
    assert top["active_voxel_fraction_state"] == "label_fraction_over_threshold"
    assert [row["label_id"] for row in summary["full_roi_vector"]] == [1, 2]
    assert summary["full_roi_vector"][0]["roi_name"] == "RegionOne_Left"
    assert Path(summary["audit"]["vector_label_order_path"]).exists()


def test_maps_atlas_is_not_misclassified_as_labels(tmp_path: Path) -> None:
    maps_path = _write_maps_atlas(tmp_path / "maps_atlas.nii.gz")
    info = detect_atlas_representation(maps_path)
    assert info["atlas_representation"] == "maps"


def test_runner_maps_atlas_fails_without_backend_fallback(tmp_path: Path) -> None:
    input_path = tmp_path / "input.nii.gz"
    maps_path = tmp_path / "maps_atlas.nii.gz"
    labels_path = tmp_path / "labels.json"
    output_path = tmp_path / "out.json"
    manifest_path = tmp_path / "manifest.csv"
    _write_nifti(input_path, np.ones((4, 4, 4), dtype=np.float32))
    _write_maps_atlas(maps_path)
    _write_label_labels(labels_path)
    _write_manifest(
        manifest_path,
        [
            {
                "case_id": "CASE_MAPS_FALLBACK",
                "task_family": "roi_quant",
                "resolved_input_path": str(input_path),
                "atlas_path": str(maps_path),
                "atlas_labels_path": str(labels_path),
                "query": "Quantify regions.",
            }
        ],
    )

    argv = sys.argv[:]
    try:
        sys.argv = [
            "run_human_typical_baseline.py",
            "--manifest",
            str(manifest_path),
            "--case-id",
            "CASE_MAPS_FALLBACK",
            "--output",
            str(output_path),
        ]
        baseline_runner.main()
    finally:
        sys.argv = argv

    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert result["status"] == "failed"
    assert result["task_result"]["roi_backend"] == "nilearn_labels"
    assert result["task_result"]["roi_backend_audit"]["fallback_reason"] == "atlas_not_labels"
    assert result["task_result"]["roi_rows"] == []


def test_schaefer_atlas_detects_as_labels_and_runner_uses_nilearn_labels(tmp_path: Path) -> None:
    info = detect_atlas_representation(REAL_ATLAS_IMAGE)
    assert info["atlas_representation"] == "labels"

    output_path = tmp_path / "real_out.json"
    manifest_path = tmp_path / "real_manifest.csv"
    _write_manifest(
        manifest_path,
        [
            {
                "case_id": "CASE_REAL_LABELS",
                "task_family": "roi_quant",
                "resolved_input_path": str(REAL_INPUT),
                "atlas_path": str(REAL_ATLAS_IMAGE),
                "atlas_labels_path": str(REAL_ATLAS_LABELS),
                "query": "Quantify regions.",
            }
        ],
    )

    argv = sys.argv[:]
    try:
        sys.argv = [
            "run_human_typical_baseline.py",
            "--manifest",
            str(manifest_path),
            "--case-id",
            "CASE_REAL_LABELS",
            "--output",
            str(output_path),
        ]
        baseline_runner.main()
    finally:
        sys.argv = argv

    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert result["task_result"]["roi_backend"] == "nilearn_labels"
    assert result["task_result"]["full_roi_rows"]
    assert result["task_result"]["full_roi_vector"]
    assert result["task_result"]["roi_agent_metadata"]["parcellation"]["extractor"] == "nilearn_labels_roi_backend"
