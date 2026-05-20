#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from nilearn.image import math_img, resample_to_img
from nilearn.maskers import NiftiLabelsMasker

from runtime_common import (
    _existing_path,
    compute_threshold_value,
    detect_atlas_representation,
    normalize_label,
    read_atlas_labels,
    write_json,
)


class NilearnLabelsBackendError(RuntimeError):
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


def _load_single_volume_nifti(path: str | Path):
    resolved_path = _existing_path(str(path)) or str(path)
    img = nib.load(str(resolved_path))
    if isinstance(img, nib.Cifti2Image):
        raise NilearnLabelsBackendError("unsupported_input_kind", f"CIFTI input is not supported by nilearn_labels backend: {resolved_path}")
    if isinstance(img, nib.GiftiImage):
        raise NilearnLabelsBackendError("unsupported_input_kind", f"GIFTI input is not supported by nilearn_labels backend: {resolved_path}")
    data = np.asarray(img.get_fdata(dtype=np.float32))
    data = np.squeeze(data)
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise NilearnLabelsBackendError(
            "unsupported_input_shape",
            f"nilearn_labels backend expects a 3D summary/stat map, got shape={data.shape} for {resolved_path}",
            {"input_path": str(resolved_path), "input_shape": list(data.shape)},
        )
    finite = np.isfinite(data)
    if not np.all(finite):
        data = np.where(finite, data, 0.0)
    return nib.Nifti1Image(data, img.affine, img.header), data


def _same_grid(img_a, img_b) -> bool:
    return tuple(int(dim) for dim in img_a.shape[:3]) == tuple(int(dim) for dim in img_b.shape[:3]) and np.allclose(img_a.affine, img_b.affine)


def detect_label_ids(labels_img, mask_img=None) -> List[int]:
    data = np.asarray(labels_img.get_fdata(dtype=np.float32))
    data = np.squeeze(data).astype(np.int32)
    if data.ndim != 3:
        raise NilearnLabelsBackendError("unexpected_labels_shape", f"expected 3D label atlas, got shape={data.shape}")
    support = np.isfinite(data)
    if mask_img is not None:
        mask_data = np.asarray(mask_img.get_fdata(dtype=np.float32))
        mask_data = np.squeeze(mask_data)
        support &= mask_data > 0
    ids = sorted(int(item) for item in np.unique(data[support]) if int(item) > 0)
    return ids


def resolve_label_metadata(
    *,
    label_ids: Sequence[int],
    labels_path: Optional[str] = None,
    explicit_labels: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    label_map: Dict[int, str] = {}
    audit: Dict[str, Any] = {"labels_path": labels_path, "label_source": "generated_fallback"}
    if explicit_labels:
        label_map = {int(label_id): str(name).strip() for label_id, name in zip(label_ids, explicit_labels) if str(name).strip()}
        audit["label_source"] = "explicit_labels"
    elif labels_path:
        label_map = read_atlas_labels(labels_path)
        audit["label_source"] = Path(labels_path).suffix.lower() or "labels_file"

    rows: List[Dict[str, Any]] = []
    unresolved: List[int] = []
    masker_labels: List[str] = []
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
        masker_labels.append(label)
    if unresolved:
        audit["unresolved_label_ids"] = unresolved
    return rows, {"metadata": rows, "masker_labels": masker_labels, "audit": audit}


def maybe_apply_mask(mask_img_path: Optional[str]) -> Tuple[Optional[Any], Dict[str, Any]]:
    if not mask_img_path:
        return None, {"mask_applied": False, "mask_img_path": None}
    path = Path(_existing_path(mask_img_path) or mask_img_path)
    if not path.exists():
        raise NilearnLabelsBackendError("mask_not_found", f"mask image not found: {mask_img_path}", {"mask_img_path": mask_img_path})
    return nib.load(str(path)), {"mask_applied": True, "mask_img_path": str(path.resolve())}


def _align_inputs(
    *,
    input_img,
    labels_img,
    mask_img,
    resampling_policy: str,
) -> Tuple[Any, Any, Optional[Any], Dict[str, Any]]:
    policy = (resampling_policy or "auto").strip().lower()
    if policy == "auto":
        policy = "labels"
    if policy not in {"data", "labels", "none"}:
        raise NilearnLabelsBackendError("invalid_resampling_policy", f"unsupported roi_labels_resampling_policy={resampling_policy!r}")

    audit: Dict[str, Any] = {"requested_policy": resampling_policy, "resolved_policy": policy, "resampled": False}
    aligned_input = input_img
    aligned_labels = labels_img
    aligned_mask = mask_img
    if policy == "data":
        if not _same_grid(labels_img, input_img):
            aligned_labels = resample_to_img(labels_img, input_img, interpolation="nearest", force_resample=True, copy_header=True)
            audit["resampled"] = True
            audit["resampled_component"] = "labels_to_input"
        if mask_img is not None and not _same_grid(mask_img, input_img):
            aligned_mask = resample_to_img(mask_img, input_img, interpolation="nearest", force_resample=True, copy_header=True)
            audit["resampled"] = True
            audit["mask_resampled_to"] = "input"
    elif policy == "labels":
        if not _same_grid(input_img, labels_img):
            aligned_input = resample_to_img(input_img, labels_img, interpolation="continuous", force_resample=True, copy_header=True)
            audit["resampled"] = True
            audit["resampled_component"] = "input_to_labels"
        if mask_img is not None and not _same_grid(mask_img, labels_img):
            aligned_mask = resample_to_img(mask_img, labels_img, interpolation="nearest", force_resample=True, copy_header=True)
            audit["resampled"] = True
            audit["mask_resampled_to"] = "labels"
    else:
        if not _same_grid(input_img, labels_img):
            raise NilearnLabelsBackendError(
                "grid_mismatch_without_resampling",
                "input image and label atlas are on different grids while roi_labels_resampling_policy=none",
                {"input_shape": list(input_img.shape), "labels_shape": list(labels_img.shape)},
            )
        if mask_img is not None and not _same_grid(mask_img, input_img):
            raise NilearnLabelsBackendError("mask_grid_mismatch_without_resampling", "mask image grid does not match aligned inputs")
    audit["aligned_input_shape"] = list(aligned_input.shape)
    audit["aligned_labels_shape"] = list(aligned_labels.shape)
    audit["aligned_mask_shape"] = list(aligned_mask.shape) if aligned_mask is not None else None
    return aligned_input, aligned_labels, aligned_mask, audit


def build_nifti_labels_masker(
    *,
    labels_img,
    labels: Sequence[str],
    mask_img=None,
):
    masker = NiftiLabelsMasker(
        labels_img=labels_img,
        labels=list(labels),
        background_label=0,
        mask_img=mask_img,
        strategy="mean",
        standardize=False,
        keep_masked_labels=False,
        resampling_target=None,
        reports=False,
    )
    audit = {
        "masker_class": "NiftiLabelsMasker",
        "background_label": 0,
        "strategy": "mean",
        "resampling_target": None,
        "keep_masked_labels": False,
        "n_labels": len(labels),
    }
    return masker, audit


def extract_label_signals(masker: NiftiLabelsMasker, input_img) -> List[Optional[float]]:
    signals = np.asarray(masker.fit_transform(input_img), dtype=np.float32)
    if signals.ndim == 0:
        vector = signals.reshape(1)
    elif signals.ndim == 1:
        vector = signals
    elif signals.ndim == 2 and signals.shape[0] == 1:
        vector = signals[0]
    else:
        raise NilearnLabelsBackendError("unexpected_masker_output", f"expected single-sample labels vector, got shape={signals.shape}")
    return [_safe_float(item) for item in vector.tolist()]


def extract_label_signals_abs(masker: NiftiLabelsMasker, input_img) -> Tuple[List[Optional[float]], Any]:
    abs_img = math_img("abs(img)", img=input_img)
    return extract_label_signals(masker, abs_img), abs_img


def compute_label_domain_stats(
    *,
    input_data: np.ndarray,
    label_data: np.ndarray,
    label_ids: Sequence[int],
    threshold_value: float,
    mask_data: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    finite_input = np.isfinite(input_data)
    active_mask = np.abs(input_data) >= threshold_value if threshold_value > 0 else np.abs(input_data) > 0
    rows: List[Dict[str, Any]] = []
    for label_id in label_ids:
        support = (label_data == int(label_id)) & finite_input
        if mask_data is not None:
            support &= mask_data > 0
        voxel_count = int(support.sum())
        if voxel_count > 0:
            abs_vals = np.abs(input_data[support])
            max_abs = _safe_float(np.max(abs_vals))
            active_fraction = _safe_float(float(np.mean(active_mask[support])))
        else:
            max_abs = None
            active_fraction = None
        rows.append(
            {
                "label_id": int(label_id),
                "voxel_count": voxel_count,
                "max_abs": max_abs,
                "active_voxel_fraction": active_fraction,
                "max_abs_state": "exact_label_domain" if voxel_count > 0 else "unavailable_empty_label",
                "active_voxel_fraction_state": "label_fraction_over_threshold" if voxel_count > 0 else "unavailable_empty_label",
            }
        )
    return rows


def convert_label_signals_to_roi_rows(
    *,
    label_metadata: Sequence[Dict[str, Any]],
    mean_signals: Sequence[Optional[float]],
    mean_abs_signals: Optional[Sequence[Optional[float]]],
    domain_stats: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    domain_by_id = {int(item["label_id"]): item for item in domain_stats}
    rows: List[Dict[str, Any]] = []
    for index, meta in enumerate(label_metadata):
        label_id = int(meta["label_id"])
        domain = domain_by_id.get(label_id, {})
        mean = _safe_float(mean_signals[index]) if index < len(mean_signals) else None
        mean_abs = None
        mean_abs_state = "unavailable"
        if mean_abs_signals is not None and index < len(mean_abs_signals):
            mean_abs = _safe_float(mean_abs_signals[index])
            mean_abs_state = "exact_abs_input_extraction" if mean_abs is not None else "unavailable"
        score = mean_abs if mean_abs is not None else abs(mean) if mean is not None else None
        rows.append(
            {
                **dict(meta),
                "mean": mean,
                "mean_abs": mean_abs,
                "max_abs": domain.get("max_abs"),
                "voxel_count": int(domain.get("voxel_count") or 0),
                "active_voxel_fraction": domain.get("active_voxel_fraction"),
                "score": score,
                "mean_abs_state": mean_abs_state,
                "max_abs_state": domain.get("max_abs_state", "unavailable"),
                "active_voxel_fraction_state": domain.get("active_voxel_fraction_state", "unavailable"),
            }
        )
    rows.sort(key=lambda item: (-(item.get("score") or 0.0), -abs(item.get("mean") or 0.0), item.get("label_id") or 0))
    return rows


def build_full_roi_rows_from_labels(roi_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    stable_rows = sorted(list(roi_rows or []), key=lambda item: ((item.get("label_id") or 0), item.get("roi_id") or 0))
    full_rows: List[Dict[str, Any]] = []
    for rank, row in enumerate(stable_rows, start=1):
        item = {
            "rank": rank,
            "roi_key": f"roi_id={row.get('roi_id')}|canonical={row.get('canonical_label') or ''}|hemisphere={row.get('hemisphere') or ''}|roi_name={row.get('roi_name') or ''}",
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
            "mean_abs_state": row.get("mean_abs_state"),
            "max_abs_state": row.get("max_abs_state"),
            "active_voxel_fraction_state": row.get("active_voxel_fraction_state"),
        }
        full_rows.append(item)
    return full_rows


def build_roi_value_vector_from_labels(roi_rows: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    full_rows = build_full_roi_rows_from_labels(roi_rows)
    vector: List[Dict[str, Any]] = []
    label_order: List[Dict[str, Any]] = []
    for row in full_rows:
        vector.append(
            {
                "rank": row["rank"],
                "roi_key": row["roi_key"],
                "roi_id": row["roi_id"],
                "label_id": row["label_id"],
                "roi_name": row["roi_name"],
                "source_label": row["source_label"],
                "canonical_label": row["canonical_label"],
                "region_family": row["region_family"],
                "hemisphere": row["hemisphere"],
                "mean": row["mean"],
                "mean_abs": row["mean_abs"],
                "max_abs": row["max_abs"],
                "voxel_count": row["voxel_count"],
                "active_voxel_fraction": row["active_voxel_fraction"],
                "score": row["score"],
                "mean_abs_state": row["mean_abs_state"],
                "max_abs_state": row["max_abs_state"],
                "active_voxel_fraction_state": row["active_voxel_fraction_state"],
            }
        )
        label_order.append(
            {
                "rank": row["rank"],
                "label_id": row["label_id"],
                "roi_id": row["roi_id"],
                "roi_key": row["roi_key"],
                "roi_name": row["roi_name"],
                "canonical_label": row["canonical_label"],
            }
        )
    return vector, label_order


def build_nilearn_labels_roi_summary(
    *,
    case_id: str,
    input_path: str,
    atlas_path: str,
    labels_path: Optional[str],
    work_dir: str | Path,
    top_k: int,
    roi_mask_img_path: Optional[str],
    roi_labels_resampling_policy: str,
    roi_use_abs_input_for_mean_abs: bool,
    threshold_policy: str,
    threshold_value: Optional[float],
    roi_positive_only: bool = False,
) -> Dict[str, Any]:
    resolved_input_path = _existing_path(input_path) or input_path
    resolved_atlas_path = _existing_path(atlas_path) or atlas_path
    resolved_labels_path = _existing_path(labels_path) if labels_path else None
    audit: Dict[str, Any] = {
        "roi_backend_requested": "nilearn_labels",
        "roi_backend_selected": "nilearn_labels",
        "input_path": str(Path(resolved_input_path).resolve()),
        "atlas_path": str(Path(resolved_atlas_path).resolve()),
        "labels_path": str(Path(resolved_labels_path).resolve()) if resolved_labels_path else None,
        "roi_use_abs_input_for_mean_abs": bool(roi_use_abs_input_for_mean_abs),
        "roi_positive_only": bool(roi_positive_only),
        "top_k": int(top_k),
        "top_k_sort_basis": "mean_abs_desc_then_abs_mean_desc_then_label_id_asc" if roi_use_abs_input_for_mean_abs else "abs_mean_desc_then_label_id_asc",
        "threshold_policy": threshold_policy,
        "threshold_value_requested": threshold_value,
    }
    atlas_detection = detect_atlas_representation(resolved_atlas_path)
    audit["atlas_detection"] = atlas_detection
    if atlas_detection["atlas_representation"] != "labels":
        raise NilearnLabelsBackendError("atlas_not_labels", f"atlas is not a 3D label atlas: {resolved_atlas_path}", {"atlas_detection": atlas_detection})

    input_img, input_data = _load_single_volume_nifti(resolved_input_path)
    labels_img = nib.load(str(resolved_atlas_path))
    mask_img, mask_audit = maybe_apply_mask(roi_mask_img_path)
    audit["mask"] = mask_audit
    aligned_input, aligned_labels, aligned_mask, alignment_audit = _align_inputs(
        input_img=input_img,
        labels_img=labels_img,
        mask_img=mask_img,
        resampling_policy=roi_labels_resampling_policy,
    )
    audit["alignment"] = alignment_audit

    aligned_input_data = np.asarray(aligned_input.get_fdata(dtype=np.float32))
    aligned_input_data = np.squeeze(aligned_input_data)
    aligned_label_data = np.asarray(aligned_labels.get_fdata(dtype=np.float32))
    aligned_label_data = np.squeeze(aligned_label_data).astype(np.int32)
    aligned_mask_data = None
    if aligned_mask is not None:
        aligned_mask_data = np.asarray(aligned_mask.get_fdata(dtype=np.float32))
        aligned_mask_data = np.squeeze(aligned_mask_data)
    scoring_mask = aligned_mask
    scoring_mask_data = aligned_mask_data
    if roi_positive_only:
        positive_mask_data = (np.isfinite(aligned_input_data) & (aligned_input_data > 0)).astype(np.uint8)
        if aligned_mask_data is not None:
            positive_mask_data = (positive_mask_data.astype(bool) & (aligned_mask_data > 0)).astype(np.uint8)
        scoring_mask = nib.Nifti1Image(positive_mask_data, aligned_input.affine, aligned_input.header)
        scoring_mask_data = positive_mask_data
        audit["positive_only"] = {
            "enabled": True,
            "definition": "include only finite input voxels with value > 0",
            "positive_voxel_count": int(positive_mask_data.sum()),
        }
    else:
        audit["positive_only"] = {"enabled": False}

    label_ids = detect_label_ids(aligned_labels, mask_img=scoring_mask)
    if not label_ids:
        raise NilearnLabelsBackendError("no_labels_after_alignment", "aligned label atlas contains no non-background labels")

    metadata_payload, metadata_extra = resolve_label_metadata(label_ids=label_ids, labels_path=resolved_labels_path)
    label_metadata = metadata_payload
    masker_labels = metadata_extra["masker_labels"]
    audit["label_resolution"] = metadata_extra["audit"]
    audit["label_resolution"]["resolved_label_ids"] = list(label_ids)

    masker, masker_audit = build_nifti_labels_masker(labels_img=aligned_labels, labels=masker_labels, mask_img=scoring_mask)
    audit["masker"] = masker_audit
    mean_signals = extract_label_signals(masker, aligned_input)
    mean_abs_signals = None
    abs_img = None
    if roi_use_abs_input_for_mean_abs:
        mean_abs_signals, abs_img = extract_label_signals_abs(masker, aligned_input)

    resolved_threshold_value = compute_threshold_value(aligned_input_data, threshold_policy, threshold_value)
    domain_stats = compute_label_domain_stats(
        input_data=aligned_input_data,
        label_data=aligned_label_data,
        label_ids=label_ids,
        threshold_value=resolved_threshold_value,
        mask_data=scoring_mask_data,
    )
    roi_rows_all = convert_label_signals_to_roi_rows(
        label_metadata=label_metadata,
        mean_signals=mean_signals,
        mean_abs_signals=mean_abs_signals,
        domain_stats=domain_stats,
    )
    roi_rows_top = [dict(item) for item in roi_rows_all[: max(0, int(top_k))]]
    full_roi_rows = build_full_roi_rows_from_labels(roi_rows_all)
    full_roi_vector, vector_label_order = build_roi_value_vector_from_labels(roi_rows_all)

    work_dir_path = Path(work_dir)
    work_dir_path.mkdir(parents=True, exist_ok=True)
    vector_label_order_path = work_dir_path / "full_roi_vector_label_order.json"
    write_json(vector_label_order_path, {"case_id": case_id, "vector_label_order": vector_label_order})

    audit["vector_label_order_path"] = str(vector_label_order_path)
    audit["n_extracted_regions"] = len(roi_rows_all)
    audit["signal_extraction"] = {
        "mean_signal_count": len(mean_signals),
        "mean_abs_signal_count": len(mean_abs_signals or []),
        "nan_to_none_applied": True,
        "threshold_value_resolved": _safe_float(resolved_threshold_value),
        "active_voxel_fraction_definition": "fraction_of_label_voxels_with_abs_input_ge_threshold_or_abs_input_gt_zero_when_threshold_is_zero",
        "max_abs_definition": "exact_abs_max_within_label_domain",
    }
    audit["abs_input_path"] = None
    if abs_img is not None:
        abs_input_path = work_dir_path / "abs_input_for_mean_abs.nii.gz"
        nib.save(abs_img, str(abs_input_path))
        audit["abs_input_path"] = str(abs_input_path)

    return {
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
            "input_shape": list(aligned_input_data.shape),
            "atlas_resampled_shape": list(aligned_label_data.shape),
            "threshold_value": _safe_float(resolved_threshold_value),
        },
    }
