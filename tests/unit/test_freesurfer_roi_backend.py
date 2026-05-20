from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "scripts"
LIB_DIR = SCRIPT_DIR / "lib"
for candidate in (str(LIB_DIR), str(SCRIPT_DIR)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

import freesurfer_roi_backend as fs_backend


ATLAS_IMAGE = Path("/home/zbr/neuro_agent/benchmarks/assets/atlases/schaefer_2018/schaefer_100_7net_2mm/atlas.nii.gz")
ATLAS_LABELS = Path("/home/zbr/neuro_agent/benchmarks/assets/atlases/schaefer_2018/schaefer_100_7net_2mm/labels.json")
REAL_INPUT = Path("/home/zbr/neuro_agent/benchmarks/assets/public/neurovault/raw/ROI_DEV_001.nii.gz")


def _write_manifest(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in rows for key in row.keys()}))
        writer.writeheader()
        writer.writerows(rows)


def _write_nifti(path: Path, value: float = 1.0) -> None:
    img = nib.Nifti1Image(np.full((6, 6, 6), value, dtype=np.float32), np.eye(4))
    img.to_filename(str(path))


def test_parse_and_convert_segstats_rows_prefers_abs_summary() -> None:
    raw_path = Path("/tmp/test_raw_segstats.summary.txt")
    abs_path = Path("/tmp/test_abs_segstats.summary.txt")
    raw_path.write_text(
        "\n".join(
            [
                "# ColHeaders Index SegId NVoxels Volume_mm3 Mean StdDev Min Max Range StructName",
                "1 17 12 12.0 -2.0 0.4 -3.0 1.0 4.0 Left-Hippocampus",
                "2 53 8 8.0 1.5 0.3 0.5 2.0 1.5 Right-Hippocampus",
            ]
        ),
        encoding="utf-8",
    )
    abs_path.write_text(
        "\n".join(
            [
                "# ColHeaders Index SegId NVoxels Volume_mm3 Mean StdDev Min Max Range StructName",
                "1 17 12 12.0 2.4 0.2 1.0 3.0 2.0 Left-Hippocampus",
                "2 53 8 8.0 1.5 0.3 0.5 2.0 1.5 Right-Hippocampus",
            ]
        ),
        encoding="utf-8",
    )

    raw_rows = fs_backend.parse_mri_segstats_summary(raw_path)
    abs_rows = fs_backend.parse_mri_segstats_summary(abs_path)
    converted = fs_backend.convert_segstats_to_roi_rows(raw_rows, abs_rows=abs_rows)
    full_rows = fs_backend.build_full_roi_rows_from_segstats(converted)
    vector, label_order = fs_backend.build_roi_value_vector_from_segstats(converted)

    assert converted[0]["roi_name"] == "Left-Hippocampus"
    assert converted[0]["mean"] == -2.0
    assert converted[0]["mean_abs"] == 2.4
    assert converted[0]["volume_mm3"] == 12.0
    assert full_rows[0]["seg_id"] == 17
    assert [item["seg_id"] for item in vector] == [17, 53]
    assert label_order[0]["canonical_label"] == "hippocampus"


def test_ensure_freesurfer_subject_uses_cached_outputs(tmp_path: Path) -> None:
    subject_dir = tmp_path / "subjects" / "case_a"
    for rel in ("mri/orig.mgz", "mri/aseg.mgz", "mri/aparc+aseg.mgz"):
        target = subject_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("stub", encoding="utf-8")

    result = fs_backend.ensure_freesurfer_subject(
        t1_path=str(tmp_path / "t1.nii.gz"),
        subject_id="case_a",
        subjects_dir=str(tmp_path / "subjects"),
    )

    assert result["status"] == "cached"
    assert result["subject_dir"] == str(subject_dir)


def test_build_freesurfer_roi_summary_success_with_mocked_commands(tmp_path: Path, monkeypatch) -> None:
    t1_path = tmp_path / "t1.nii.gz"
    input_path = tmp_path / "input.nii.gz"
    _write_nifti(t1_path, 2.0)
    _write_nifti(input_path, 3.0)
    trace = []
    warnings = []

    monkeypatch.setattr(fs_backend, "freesurfer_is_available", lambda: (True, {"commands": {"recon-all": "/usr/bin/recon-all"}}))
    monkeypatch.setattr(
        fs_backend,
        "ensure_freesurfer_subject",
        lambda **kwargs: {
            "subject_id": "case_success_fs",
            "subjects_dir": str(tmp_path / "subjects"),
            "subject_dir": str(tmp_path / "subjects" / "case_success_fs"),
            "status": "cached",
            "missing_required_outputs": [],
            "recon_all_logs": {},
        },
    )
    monkeypatch.setattr(
        fs_backend,
        "choose_freesurfer_segmentation",
        lambda *args, **kwargs: {"segmentation_mode": "aparc_aseg", "segmentation_path": str(tmp_path / "subjects" / "case_success_fs" / "mri" / "aparc+aseg.mgz")},
    )
    monkeypatch.setattr(
        fs_backend,
        "resample_input_for_segstats",
        lambda **kwargs: {
            "input_path_for_segstats": str(input_path),
            "resampled": False,
            "geometry_match": True,
            "interpolation": None,
            "vol2vol_logs": {"cache_hit": True},
        },
    )
    monkeypatch.setattr(
        fs_backend,
        "run_mri_segstats",
        lambda **kwargs: {"summary_path": str(kwargs["summary_path"]), "logs": {"cache_hit": True}},
    )
    monkeypatch.setattr(
        fs_backend,
        "parse_mri_segstats_summary",
        lambda summary_path: [
            {
                "seg_id": 53 if "abs" not in str(summary_path) else 17,
                "seg_name": "Right-Hippocampus" if "abs" not in str(summary_path) else "Left-Hippocampus",
                "n_voxels": 8 if "abs" not in str(summary_path) else 12,
                "volume_mm3": 8.0 if "abs" not in str(summary_path) else 12.0,
                "intensity_mean": 1.5 if "abs" not in str(summary_path) else 2.4,
                "intensity_std": 0.3,
                "intensity_min": 0.5,
                "intensity_max": 2.0,
                "intensity_range": 1.5,
                "raw_columns": {},
            }
        ],
    )

    summary = fs_backend.build_freesurfer_roi_summary(
        row={"t1_path": str(t1_path)},
        case_id="CASE_SUCCESS",
        input_path=str(input_path),
        top_k=5,
        roi_backend="freesurfer",
        roi_backend_fallback=True,
        freesurfer_subjects_dir=str(tmp_path / "subjects"),
        freesurfer_segmentation_mode="aparc_aseg",
        freesurfer_force_rebuild=False,
        freesurfer_strict=False,
        freesurfer_keep_intermediates=True,
        freesurfer_use_abs_input_for_mean_abs=True,
        freesurfer_target_requires_resample="auto",
        trace_log=trace,
        warnings=warnings,
    )

    assert summary["roi_rows"]
    assert summary["audit"]["subject"]["status"] == "cached"
    assert summary["full_roi_vector"][0]["seg_id"] in {17, 53}
    assert Path(summary["audit"]["vector_label_order_path"]).exists()
    assert any(item["stage"] == "ensure_freesurfer_subject" for item in trace)
