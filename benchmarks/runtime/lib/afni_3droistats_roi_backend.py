#!/usr/bin/env python3
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from nilearn.image import resample_to_img

from runtime_common import (
    _existing_path,
    detect_atlas_representation,
    normalize_label,
    read_atlas_labels,
    write_json,
)


class AFNI3dROIStatsBackendError(RuntimeError):
    def __init__(self, reason: str, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.reason = reason
        self.details = details or {}


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        out = float(value)
    except Exception:
        return None
    if np.isnan(out) or np.isinf(out):
        return None
    return out


def _safe_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except Exception:
        return None


def _load_single_volume_nifti(path: str | Path, *, kind: str):
    resolved_path = _existing_path(str(path)) or str(path)
    img = nib.load(str(resolved_path))
    if isinstance(img, nib.Cifti2Image):
        raise AFNI3dROIStatsBackendError(f"unsupported_{kind}_kind", f"{kind} CIFTI is not supported by afni_3droistats backend: {resolved_path}")
    if isinstance(img, nib.GiftiImage):
        raise AFNI3dROIStatsBackendError(f"unsupported_{kind}_kind", f"{kind} GIFTI is not supported by afni_3droistats backend: {resolved_path}")
    data = np.asarray(img.get_fdata(dtype=np.float32))
    data = np.squeeze(data)
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise AFNI3dROIStatsBackendError(
            f"unsupported_{kind}_shape",
            f"afni_3droistats backend expects a 3D NIfTI {kind}, got shape={data.shape} for {resolved_path}",
            {f"{kind}_path": str(resolved_path), f"{kind}_shape": list(data.shape)},
        )
    finite = np.isfinite(data)
    if not np.all(finite):
        data = np.where(finite, data, 0.0)
    return nib.Nifti1Image(data, img.affine, img.header), data


def _resolve_label_map(label_ids: Sequence[int], labels_path: Optional[str]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    label_map: Dict[int, str] = {}
    audit: Dict[str, Any] = {"labels_path": labels_path, "label_source": "generated_fallback"}
    if labels_path:
        label_map = read_atlas_labels(labels_path)
        audit["label_source"] = Path(labels_path).suffix.lower() or "labels_file"

    rows: List[Dict[str, Any]] = []
    unresolved: List[int] = []
    for label_id in label_ids:
        label = str(label_map.get(int(label_id)) or f"ROI_{int(label_id)}")
        if int(label_id) not in label_map:
            unresolved.append(int(label_id))
        norm = normalize_label(label)
        rows.append(
            {
                "label_id": int(label_id),
                "roi_id": int(label_id),
                "source_label": label,
                "roi_name": label,
                "canonical_label": norm["canonical_label"],
                "region_family": norm["region_family"],
                "hemisphere": norm["hemisphere"],
                "label_aliases": norm["aliases"],
            }
        )
    if unresolved:
        audit["unresolved_label_ids"] = unresolved
    return rows, audit


def _grid_summary(input_img, atlas_img) -> Dict[str, Any]:
    input_shape = tuple(int(dim) for dim in input_img.shape[:3])
    atlas_shape = tuple(int(dim) for dim in atlas_img.shape[:3])
    same_shape = input_shape == atlas_shape
    same_affine = bool(np.allclose(input_img.affine, atlas_img.affine))
    return {
        "input_shape": list(input_shape),
        "atlas_shape": list(atlas_shape),
        "same_shape": same_shape,
        "same_affine": same_affine,
        "input_zooms": [float(x) for x in input_img.header.get_zooms()[:3]],
        "atlas_zooms": [float(x) for x in atlas_img.header.get_zooms()[:3]],
        "input_affine": np.asarray(input_img.affine).round(6).tolist(),
        "atlas_affine": np.asarray(atlas_img.affine).round(6).tolist(),
    }


def _resample_label_atlas_to_input_grid(atlas_img, input_img, work_dir: Path) -> Tuple[Any, np.ndarray, Path, Dict[str, Any]]:
    before = _grid_summary(input_img, atlas_img)
    if before["same_shape"] and before["same_affine"]:
        aligned_img = atlas_img
        resampled = False
    else:
        aligned_img = resample_to_img(
            source_img=atlas_img,
            target_img=input_img,
            interpolation="nearest",
            force_resample=True,
            copy_header=True,
        )
        resampled = True
    atlas_data_float = np.asarray(aligned_img.get_fdata(dtype=np.float32))
    atlas_data_float = np.squeeze(atlas_data_float)
    if atlas_data_float.ndim != 3:
        raise AFNI3dROIStatsBackendError("unsupported_atlas_shape", f"resampled atlas is not 3D, got shape={atlas_data_float.shape}")
    rounded = np.round(atlas_data_float)
    if not np.allclose(atlas_data_float, rounded):
        raise AFNI3dROIStatsBackendError(
            "resampled_atlas_not_integer_labels",
            "nearest-neighbor resampled atlas contains non-integer values",
            {"atlas_shape": list(atlas_data_float.shape)},
        )
    atlas_data = rounded.astype(np.int32)
    if np.any(atlas_data < 0):
        raise AFNI3dROIStatsBackendError("atlas_negative_labels", "resampled atlas contains negative label ids")
    aligned_path = work_dir / "atlas_resampled_to_input_grid.nii.gz"
    nib.save(nib.Nifti1Image(atlas_data.astype(np.int16), input_img.affine, input_img.header), str(aligned_path))
    after_img = nib.load(str(aligned_path))
    audit = {
        "policy": "fixed_atlas_resampled_to_current_input_grid",
        "resampled": resampled,
        "interpolation": "nearest",
        "before": before,
        "after": _grid_summary(input_img, after_img),
        "resampled_atlas_path": str(aligned_path),
    }
    return after_img, atlas_data, aligned_path, audit


def _resample_input_to_label_atlas_grid(input_img, atlas_img, work_dir: Path) -> Tuple[Any, np.ndarray, Path, Path, Dict[str, Any]]:
    before = _grid_summary(input_img, atlas_img)
    if before["same_shape"] and before["same_affine"]:
        aligned_input_img = input_img
        resampled = False
    else:
        aligned_input_img = resample_to_img(
            source_img=input_img,
            target_img=atlas_img,
            interpolation="continuous",
            force_resample=True,
            copy_header=True,
        )
        resampled = True
    input_data = np.asarray(aligned_input_img.get_fdata(dtype=np.float32))
    input_data = np.squeeze(input_data)
    input_data = np.where(np.isfinite(input_data), input_data, 0.0)

    atlas_data_float = np.asarray(atlas_img.get_fdata(dtype=np.float32))
    atlas_data_float = np.squeeze(atlas_data_float)
    if atlas_data_float.ndim != 3:
        raise AFNI3dROIStatsBackendError("unsupported_atlas_shape", f"atlas is not 3D, got shape={atlas_data_float.shape}")
    rounded = np.round(atlas_data_float)
    if not np.allclose(atlas_data_float, rounded):
        raise AFNI3dROIStatsBackendError(
            "atlas_not_integer_labels",
            "label-grid atlas contains non-integer values",
            {"atlas_shape": list(atlas_data_float.shape)},
        )
    atlas_data = rounded.astype(np.int32)

    aligned_input_path = work_dir / "input_resampled_to_atlas_grid.nii.gz"
    atlas_mask_path = work_dir / "atlas_on_native_label_grid.nii.gz"
    nib.save(nib.Nifti1Image(input_data.astype(np.float32), atlas_img.affine, atlas_img.header), str(aligned_input_path))
    nib.save(nib.Nifti1Image(atlas_data.astype(np.int16), atlas_img.affine, atlas_img.header), str(atlas_mask_path))
    after_img = nib.load(str(aligned_input_path))
    audit = {
        "policy": "current_input_resampled_to_fixed_atlas_grid",
        "resampled": resampled,
        "interpolation": "continuous",
        "before": before,
        "after": _grid_summary(after_img, atlas_img),
        "resampled_input_path": str(aligned_input_path),
        "atlas_mask_path": str(atlas_mask_path),
    }
    return after_img, input_data, aligned_input_path, atlas_mask_path, audit


def _run_3droistats(abs_input_path: Path, atlas_path: str, work_dir: Path) -> Tuple[List[Optional[int]], List[Optional[float]], str]:
    binary = shutil.which("3dROIstats")
    if not binary:
        raise AFNI3dROIStatsBackendError("afni_not_available", "3dROIstats executable was not found in PATH")
    cmd = [binary, "-mask", str(atlas_path), "-nzvoxels", "-nzmean", str(abs_input_path)]
    proc = subprocess.run(cmd, cwd=str(work_dir), capture_output=True, text=True)
    if proc.returncode != 0:
        raise AFNI3dROIStatsBackendError(
            "afni_command_failed",
            f"3dROIstats failed with exit code {proc.returncode}",
            {"command": cmd, "stdout": proc.stdout, "stderr": proc.stderr},
        )
    counts, means = _parse_3droistats_output(proc.stdout)
    return counts, means, binary


def _parse_3droistats_output(stdout: str) -> Tuple[List[Optional[int]], List[Optional[float]]]:
    lines = [line.strip() for line in str(stdout or "").splitlines() if line.strip()]
    if len(lines) < 2:
        raise AFNI3dROIStatsBackendError("unexpected_afni_output", "3dROIstats did not return a parseable header/data table", {"stdout": stdout})
    header_tokens = lines[-2].split()
    data_tokens = lines[-1].split()
    if len(header_tokens) != len(data_tokens):
        raise AFNI3dROIStatsBackendError(
            "unexpected_afni_output",
            "3dROIstats header/data column count mismatch",
            {"header": lines[-2], "data": lines[-1], "stdout": stdout},
        )

    counts: List[Optional[int]] = []
    means: List[Optional[float]] = []
    for header, value in zip(header_tokens, data_tokens):
        key = header.strip().lower()
        if key.startswith("file") or key.startswith("sub-brick"):
            continue
        if "nzvoxel" in key or "nzcount" in key or "nzvox" in key:
            counts.append(_safe_int(value))
        elif "nzmean" in key:
            means.append(_safe_float(value))
    if not counts or not means:
        raise AFNI3dROIStatsBackendError(
            "unexpected_afni_output",
            "3dROIstats output did not contain nzvoxels/nzmean columns",
            {"header": lines[-2], "data": lines[-1], "stdout": stdout},
        )
    return counts, means


def _build_ranked_rows(
    *,
    input_data: np.ndarray,
    atlas_data: np.ndarray,
    label_metadata: Sequence[Dict[str, Any]],
    label_ids: Sequence[int],
    afni_counts: Sequence[Optional[int]],
    afni_means: Sequence[Optional[float]],
) -> List[Dict[str, Any]]:
    if len(afni_counts) != len(label_ids) or len(afni_means) != len(label_ids):
        raise AFNI3dROIStatsBackendError(
            "unexpected_afni_output",
            "3dROIstats output length does not match atlas label count",
            {"n_labels": len(label_ids), "n_afni_counts": len(afni_counts), "n_afni_means": len(afni_means)},
        )

    rows: List[Dict[str, Any]] = []
    for index, meta in enumerate(label_metadata):
        label_id = int(label_ids[index])
        mask = atlas_data == label_id
        voxel_count = int(mask.sum())
        vals = input_data[mask]
        vals = vals[np.isfinite(vals)]
        mean = _safe_float(np.mean(vals)) if vals.size else None
        mean_abs = _safe_float(afni_means[index])
        active_voxel_count = int(afni_counts[index] or 0)
        active_voxel_fraction = _safe_float(active_voxel_count / voxel_count) if voxel_count > 0 else None
        max_abs = _safe_float(np.max(np.abs(vals))) if vals.size else None
        rows.append(
            {
                **dict(meta),
                "mean": mean,
                "mean_abs": mean_abs,
                "max_abs": max_abs,
                "voxel_count": voxel_count,
                "active_voxel_fraction": active_voxel_fraction,
                "score": mean_abs,
                "mean_state": "python_mean_exact_label_domain",
                "mean_abs_state": "afni_3droistats_nzmean_abs_input",
                "max_abs_state": "python_abs_max_exact_label_domain",
                "active_voxel_fraction_state": "afni_nzvoxels_over_total_voxel_count",
                "afni_nonzero_voxel_count": active_voxel_count,
            }
        )
    rows.sort(
        key=lambda item: (
            -(item.get("mean_abs") or 0.0),
            -(item.get("active_voxel_fraction") or 0.0),
            item.get("roi_id") or 0,
        )
    )
    return rows


def _build_full_rows_and_vector(roi_rows: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    stable_rows = sorted(list(roi_rows or []), key=lambda item: ((item.get("label_id") or 0), item.get("roi_id") or 0))
    full_rows: List[Dict[str, Any]] = []
    vector: List[Dict[str, Any]] = []
    label_order: List[Dict[str, Any]] = []
    for rank, row in enumerate(stable_rows, start=1):
        roi_key = f"roi_id={row.get('roi_id')}|canonical={row.get('canonical_label') or ''}|hemisphere={row.get('hemisphere') or ''}|roi_name={row.get('roi_name') or ''}"
        full_row = {
            "rank": rank,
            "roi_key": roi_key,
            "roi_id": row.get("roi_id"),
            "label_id": row.get("label_id"),
            "roi_name": row.get("roi_name"),
            "source_label": row.get("source_label"),
            "canonical_label": row.get("canonical_label"),
            "region_family": row.get("region_family"),
            "hemisphere": row.get("hemisphere"),
            "label_aliases": list(row.get("label_aliases") or []),
            "mean": row.get("mean"),
            "mean_abs": row.get("mean_abs"),
            "max_abs": row.get("max_abs"),
            "voxel_count": row.get("voxel_count"),
            "active_voxel_fraction": row.get("active_voxel_fraction"),
            "score": row.get("score"),
            "mean_state": row.get("mean_state"),
            "mean_abs_state": row.get("mean_abs_state"),
            "max_abs_state": row.get("max_abs_state"),
            "active_voxel_fraction_state": row.get("active_voxel_fraction_state"),
            "afni_nonzero_voxel_count": row.get("afni_nonzero_voxel_count"),
        }
        full_rows.append(full_row)
        vector.append(
            {
                "rank": rank,
                "roi_key": roi_key,
                "roi_id": row.get("roi_id"),
                "label_id": row.get("label_id"),
                "roi_name": row.get("roi_name"),
                "source_label": row.get("source_label"),
                "canonical_label": row.get("canonical_label"),
                "region_family": row.get("region_family"),
                "hemisphere": row.get("hemisphere"),
                "mean": row.get("mean"),
                "mean_abs": row.get("mean_abs"),
                "max_abs": row.get("max_abs"),
                "voxel_count": row.get("voxel_count"),
                "active_voxel_fraction": row.get("active_voxel_fraction"),
                "score": row.get("score"),
                "mean_state": row.get("mean_state"),
                "mean_abs_state": row.get("mean_abs_state"),
                "max_abs_state": row.get("max_abs_state"),
                "active_voxel_fraction_state": row.get("active_voxel_fraction_state"),
                "afni_nonzero_voxel_count": row.get("afni_nonzero_voxel_count"),
            }
        )
        label_order.append(
            {
                "rank": rank,
                "label_id": row.get("label_id"),
                "roi_id": row.get("roi_id"),
                "roi_key": roi_key,
                "roi_name": row.get("roi_name"),
                "canonical_label": row.get("canonical_label"),
            }
        )
    return full_rows, vector, label_order


def build_afni_3droistats_roi_summary(
    *,
    case_id: str,
    input_path: str,
    atlas_path: str,
    labels_path: Optional[str],
    work_dir: str | Path,
    top_k: int,
    roi_grid_policy: str = "atlas_to_input",
    roi_positive_only: bool = False,
) -> Dict[str, Any]:
    work_dir_path = Path(work_dir)
    work_dir_path.mkdir(parents=True, exist_ok=True)
    resolved_input_path = _existing_path(input_path) or input_path
    resolved_atlas_path = _existing_path(atlas_path) or atlas_path
    resolved_labels_path = _existing_path(labels_path) if labels_path else None
    audit: Dict[str, Any] = {
        "roi_backend_requested": "afni_3droistats",
        "roi_backend_selected": "afni_3droistats",
        "input_path": str(Path(resolved_input_path).resolve()),
        "atlas_path": str(Path(resolved_atlas_path).resolve()),
        "labels_path": str(Path(resolved_labels_path).resolve()) if resolved_labels_path else None,
        "top_k": int(top_k),
        "roi_positive_only": bool(roi_positive_only),
        "top_k_sort_basis": "mean_abs_desc_then_active_voxel_fraction_desc_then_roi_id_asc",
        "full_vector_constructed": False,
    }

    binary = shutil.which("3dROIstats")
    if not binary:
        raise AFNI3dROIStatsBackendError("afni_not_available", "3dROIstats executable was not found in PATH")
    audit["afni_binary"] = binary

    atlas_detection = detect_atlas_representation(resolved_atlas_path)
    audit["atlas_detection"] = atlas_detection
    if atlas_detection.get("atlas_representation") != "labels":
        raise AFNI3dROIStatsBackendError(
            "atlas_not_labels",
            f"atlas is not a 3D label atlas: {resolved_atlas_path}",
            {"atlas_detection": atlas_detection},
        )

    input_img, input_data = _load_single_volume_nifti(resolved_input_path, kind="input")
    atlas_img = nib.load(str(resolved_atlas_path))
    original_atlas_data_float = np.asarray(atlas_img.get_fdata(dtype=np.float32))
    original_atlas_data_float = np.squeeze(original_atlas_data_float)
    if original_atlas_data_float.ndim != 3:
        raise AFNI3dROIStatsBackendError("unsupported_atlas_shape", f"afni_3droistats backend expects a 3D label atlas, got shape={original_atlas_data_float.shape}")
    original_rounded = np.round(original_atlas_data_float)
    if not np.allclose(original_atlas_data_float, original_rounded):
        raise AFNI3dROIStatsBackendError(
            "atlas_not_integer_labels",
            f"atlas contains non-integer values and is not valid for afni_3droistats backend: {resolved_atlas_path}",
            {"atlas_path": str(Path(resolved_atlas_path).resolve())},
        )
    if np.any(original_rounded.astype(np.int32) < 0):
        raise AFNI3dROIStatsBackendError(
            "atlas_negative_labels",
            f"atlas contains negative label ids and is not valid for afni_3droistats backend: {resolved_atlas_path}",
            {"atlas_path": str(Path(resolved_atlas_path).resolve())},
        )

    grid_policy = (roi_grid_policy or "atlas_to_input").strip().lower()
    if grid_policy in {"data", "atlas_to_input", "labels_to_input"}:
        grid_policy = "atlas_to_input"
    elif grid_policy in {"labels", "input_to_atlas", "input_to_labels"}:
        grid_policy = "input_to_atlas"
    else:
        raise AFNI3dROIStatsBackendError("invalid_roi_grid_policy", f"unsupported roi_grid_policy={roi_grid_policy!r}")
    audit["roi_grid_policy_requested"] = roi_grid_policy
    audit["roi_grid_policy_resolved"] = grid_policy

    if grid_policy == "atlas_to_input":
        analysis_img = input_img
        analysis_data = input_data
        aligned_atlas_img, atlas_data, afni_mask_path, grid_audit = _resample_label_atlas_to_input_grid(atlas_img, analysis_img, work_dir_path)
    else:
        analysis_img, analysis_data, _, afni_mask_path, grid_audit = _resample_input_to_label_atlas_grid(input_img, atlas_img, work_dir_path)
        aligned_atlas_img = atlas_img
        atlas_data = np.asarray(atlas_img.get_fdata(dtype=np.float32))
        atlas_data = np.squeeze(atlas_data).round().astype(np.int32)
    audit["grid_alignment"] = grid_audit
    if roi_positive_only:
        positive_support = np.isfinite(analysis_data) & (analysis_data > 0)
        atlas_data = np.where(positive_support, atlas_data, 0).astype(np.int32, copy=False)
        afni_mask_path = work_dir_path / "atlas_positive_voxels_only_for_afni_3droistats.nii.gz"
        nib.save(nib.Nifti1Image(atlas_data.astype(np.int16), analysis_img.affine, analysis_img.header), str(afni_mask_path))
        audit["positive_only"] = {
            "enabled": True,
            "definition": "AFNI mask labels retained only where finite input value > 0",
            "positive_voxel_count": int(positive_support.sum()),
            "afni_mask_path": str(afni_mask_path),
        }
    else:
        audit["positive_only"] = {"enabled": False}
    label_ids = sorted(int(item) for item in np.unique(atlas_data) if int(item) > 0)
    if not label_ids:
        raise AFNI3dROIStatsBackendError("atlas_has_no_roi_labels", f"atlas contains no non-zero ROI labels: {resolved_atlas_path}")
    label_metadata, label_audit = _resolve_label_map(label_ids, resolved_labels_path)
    audit["label_resolution"] = label_audit
    audit["label_resolution"]["resolved_label_ids"] = list(label_ids)

    abs_input_data = np.abs(analysis_data).astype(np.float32, copy=False)
    abs_input_path = work_dir_path / "abs_input_for_afni_3droistats.nii.gz"
    nib.save(nib.Nifti1Image(abs_input_data, analysis_img.affine, analysis_img.header), str(abs_input_path))
    audit["abs_input_path"] = str(abs_input_path)

    afni_counts, afni_means, binary = _run_3droistats(abs_input_path, str(afni_mask_path), work_dir_path)
    audit["afni_binary"] = binary
    audit["afni_output_summary"] = {"n_nzvoxels": len(afni_counts), "n_nzmean": len(afni_means)}

    roi_rows_all = _build_ranked_rows(
        input_data=analysis_data,
        atlas_data=atlas_data,
        label_metadata=label_metadata,
        label_ids=label_ids,
        afni_counts=afni_counts,
        afni_means=afni_means,
    )
    roi_rows_top = [dict(item) for item in roi_rows_all[: max(0, int(top_k))]]
    full_roi_rows, full_roi_vector, vector_label_order = _build_full_rows_and_vector(roi_rows_all)
    if not full_roi_vector:
        raise AFNI3dROIStatsBackendError("full_vector_construction_failed", "afni_3droistats backend failed to construct full_roi_vector")

    vector_label_order_path = work_dir_path / "full_roi_vector_label_order.json"
    write_json(vector_label_order_path, {"case_id": case_id, "vector_label_order": vector_label_order})
    audit["vector_label_order_path"] = str(vector_label_order_path)
    audit["n_extracted_regions"] = len(roi_rows_all)
    audit["full_vector_constructed"] = bool(full_roi_vector)
    audit["signal_extraction"] = {
        "mean_definition": "python_mean_exact_label_domain",
        "mean_abs_definition": "afni_3droistats_nzmean_of_abs_input",
        "active_voxel_fraction_definition": "afni_nzvoxels_divided_by_python_total_voxel_count",
        "max_abs_definition": "python_abs_max_exact_label_domain",
    }

    return {
        "backend_name": "afni_3droistats",
        "roi_rows": roi_rows_top,
        "all_roi_rows": roi_rows_all,
        "full_roi_rows": full_roi_rows,
        "full_roi_vector": full_roi_vector,
        "vector_label_order": vector_label_order,
        "audit": audit,
        "summary": {
            "n_ranked_rois": len(roi_rows_all),
            "top_roi_names": [row["roi_name"] for row in roi_rows_top],
            "top_canonical_labels": [row["canonical_label"] for row in roi_rows_top],
        },
        "stats": {
            "input_shape": list(analysis_data.shape),
            "atlas_resampled_shape": list(atlas_data.shape),
            "threshold_value": None,
            "full_vector_constructed": True,
            "roi_grid_policy": grid_policy,
            "atlas_resampled_to_input_grid": bool(grid_audit.get("resampled")) if grid_policy == "atlas_to_input" else False,
            "input_resampled_to_atlas_grid": bool(grid_audit.get("resampled")) if grid_policy == "input_to_atlas" else False,
        },
    }
