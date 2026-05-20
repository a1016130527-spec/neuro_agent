#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np
from nilearn.image import math_img, resample_to_img
from nilearn.maskers import NiftiMapsMasker

from runtime_common import (
    build_full_roi_rows,
    build_roi_value_vector,
    compute_threshold_value,
    detect_atlas_representation,
    normalize_label,
    parse_boolish,
    read_json,
    write_json,
)


class NilearnMapsBackendError(RuntimeError):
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
    img = nib.load(str(path))
    if isinstance(img, nib.Cifti2Image):
        raise NilearnMapsBackendError("unsupported_input_kind", f"CIFTI input is not supported by nilearn_maps backend: {path}")
    if isinstance(img, nib.GiftiImage):
        raise NilearnMapsBackendError("unsupported_input_kind", f"GIFTI input is not supported by nilearn_maps backend: {path}")
    data = np.asarray(img.get_fdata(dtype=np.float32))
    data = np.squeeze(data)
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise NilearnMapsBackendError(
            "unsupported_input_shape",
            f"nilearn_maps backend expects a 3D summary/stat map, got shape={data.shape} for {path}",
            {"input_path": str(path), "input_shape": list(data.shape)},
        )
    return nib.Nifti1Image(data, img.affine, img.header), data


def _same_grid(img_a, img_b) -> bool:
    return tuple(int(dim) for dim in img_a.shape[:3]) == tuple(int(dim) for dim in img_b.shape[:3]) and np.allclose(img_a.affine, img_b.affine)


def resolve_map_labels(
    *,
    maps_count: int,
    labels_path: Optional[str] = None,
    explicit_map_names: Optional[Sequence[str]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    audit: Dict[str, Any] = {"labels_path": labels_path, "label_source": "generated_fallback"}
    names: List[str] = []

    if explicit_map_names:
        names = [str(item).strip() for item in explicit_map_names if str(item).strip()]
        audit["label_source"] = "explicit_map_names"
    elif labels_path:
        payload = read_json(labels_path)
        candidate_names: List[str] = []
        if isinstance(payload, dict) and isinstance(payload.get("labels"), list):
            raw = [str(item).strip() for item in payload.get("labels") or [] if str(item).strip()]
            if len(raw) == maps_count + 1 and raw and raw[0].strip().lower() in {"background", "bg", "0"}:
                candidate_names = raw[1:]
                audit["label_source"] = "json_labels_with_background"
            elif len(raw) == maps_count:
                candidate_names = raw
                audit["label_source"] = "json_labels"
        elif isinstance(payload, dict):
            ordered: List[Tuple[int, str]] = []
            for key, value in payload.items():
                if key == "atlas_name":
                    continue
                try:
                    ordered.append((int(key), str(value).strip()))
                except Exception:
                    continue
            ordered.sort(key=lambda item: item[0])
            if ordered and len(ordered) == maps_count + 1 and ordered[0][0] == 0:
                candidate_names = [name for _, name in ordered[1:]]
                audit["label_source"] = "json_indexed_labels_with_background"
            elif len(ordered) == maps_count:
                candidate_names = [name for _, name in ordered]
                audit["label_source"] = "json_indexed_labels"
        if candidate_names:
            names = candidate_names

    if len(names) != maps_count:
        audit["label_count_mismatch"] = {"expected": maps_count, "resolved": len(names)}
        names = [names[idx] if idx < len(names) and names[idx] else f"Map_{idx + 1}" for idx in range(maps_count)]

    rows: List[Dict[str, Any]] = []
    for map_index, label in enumerate(names):
        norm = normalize_label(label)
        rows.append(
            {
                "map_index": map_index,
                "roi_id": map_index + 1,
                "source_label": label,
                "roi_name": label,
                "canonical_label": norm["canonical_label"],
                "region_family": norm["region_family"],
                "hemisphere": norm["hemisphere"],
                "label_aliases": norm["aliases"],
            }
        )
    return rows, audit


def maybe_apply_mask(mask_img_path: Optional[str]) -> Tuple[Optional[Any], Dict[str, Any]]:
    if not mask_img_path:
        return None, {"mask_applied": False, "mask_img_path": None}
    path = Path(mask_img_path)
    if not path.exists():
        raise NilearnMapsBackendError("mask_not_found", f"mask image not found: {mask_img_path}", {"mask_img_path": mask_img_path})
    return nib.load(str(path)), {"mask_applied": True, "mask_img_path": str(path.resolve())}


def _align_inputs(
    *,
    input_img,
    maps_img,
    mask_img,
    resampling_policy: str,
) -> Tuple[Any, Any, Optional[Any], Dict[str, Any]]:
    policy = (resampling_policy or "auto").strip().lower()
    if policy == "auto":
        policy = "data"
    if policy not in {"data", "maps", "none"}:
        raise NilearnMapsBackendError("invalid_resampling_policy", f"unsupported roi_maps_resampling_policy={resampling_policy!r}")

    audit: Dict[str, Any] = {"requested_policy": resampling_policy, "resolved_policy": policy, "resampled": False}
    aligned_input = input_img
    aligned_maps = maps_img
    aligned_mask = mask_img

    if policy == "data":
        if not _same_grid(maps_img, input_img):
            aligned_maps = resample_to_img(maps_img, input_img, interpolation="continuous", force_resample=True, copy_header=True)
            audit["resampled"] = True
            audit["resampled_component"] = "maps_to_input"
        if mask_img is not None and not _same_grid(mask_img, input_img):
            aligned_mask = resample_to_img(mask_img, input_img, interpolation="nearest", force_resample=True, copy_header=True)
            audit["resampled"] = True
            audit["mask_resampled_to"] = "input"
    elif policy == "maps":
        if not _same_grid(input_img, maps_img):
            aligned_input = resample_to_img(input_img, maps_img, interpolation="continuous", force_resample=True, copy_header=True)
            audit["resampled"] = True
            audit["resampled_component"] = "input_to_maps"
        if mask_img is not None and not _same_grid(mask_img, maps_img):
            aligned_mask = resample_to_img(mask_img, maps_img, interpolation="nearest", force_resample=True, copy_header=True)
            audit["resampled"] = True
            audit["mask_resampled_to"] = "maps"
    else:
        if not _same_grid(input_img, maps_img):
            raise NilearnMapsBackendError(
                "grid_mismatch_without_resampling",
                "input image and maps atlas are on different grids while roi_maps_resampling_policy=none",
                {
                    "input_shape": list(input_img.shape),
                    "maps_shape": list(maps_img.shape),
                },
            )
        if mask_img is not None and not _same_grid(mask_img, input_img):
            raise NilearnMapsBackendError("mask_grid_mismatch_without_resampling", "mask image grid does not match aligned inputs")

    audit["aligned_input_shape"] = list(aligned_input.shape)
    audit["aligned_maps_shape"] = list(aligned_maps.shape)
    audit["aligned_mask_shape"] = list(aligned_mask.shape) if aligned_mask is not None else None
    return aligned_input, aligned_maps, aligned_mask, audit


def build_nifti_maps_masker(
    *,
    maps_img,
    mask_img=None,
    keep_masked_maps: bool = False,
):
    masker = NiftiMapsMasker(
        maps_img=maps_img,
        mask_img=mask_img,
        allow_overlap=True,
        standardize=False,
        keep_masked_maps=keep_masked_maps,
        resampling_target=None,
        reports=False,
    )
    audit = {
        "masker_class": "NiftiMapsMasker",
        "allow_overlap": True,
        "keep_masked_maps": bool(keep_masked_maps),
        "resampling_target": None,
    }
    return masker, audit


def extract_map_signals(masker: NiftiMapsMasker, input_img) -> List[Optional[float]]:
    signals = np.asarray(masker.fit_transform(input_img), dtype=np.float32)
    if signals.ndim == 1:
        vector = signals
    elif signals.ndim == 2 and signals.shape[0] == 1:
        vector = signals[0]
    else:
        raise NilearnMapsBackendError("unexpected_masker_output", f"expected single-sample maps vector, got shape={signals.shape}")
    return [_safe_float(item) for item in vector.tolist()]


def extract_map_signals_abs(masker: NiftiMapsMasker, input_img) -> Tuple[List[Optional[float]], Any]:
    abs_img = math_img("abs(img)", img=input_img)
    return extract_map_signals(masker, abs_img), abs_img


def _compute_support_metrics(
    *,
    input_data: np.ndarray,
    maps_data: np.ndarray,
    threshold_value: float,
    mask_data: Optional[np.ndarray] = None,
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    finite_input = np.isfinite(input_data)
    active_mask = np.abs(input_data) >= threshold_value if threshold_value > 0 else np.abs(input_data) > 0
    for map_index in range(maps_data.shape[-1]):
        weights = np.asarray(maps_data[..., map_index], dtype=np.float32)
        support = np.isfinite(weights) & (np.abs(weights) > 0)
        if mask_data is not None:
            support &= np.asarray(mask_data > 0, dtype=bool)
        support &= finite_input
        voxel_count = int(support.sum())
        if voxel_count > 0:
            selected = np.abs(input_data[support])
            max_abs = _safe_float(np.max(selected)) if selected.size else None
            active_fraction = _safe_float(float(np.mean(active_mask[support])))
        else:
            max_abs = None
            active_fraction = None
        out.append(
            {
                "map_index": map_index,
                "voxel_count": voxel_count,
                "max_abs": max_abs,
                "active_voxel_fraction": active_fraction,
                "max_abs_state": "exact_support_mask" if voxel_count > 0 else "unavailable_empty_support",
                "active_voxel_fraction_state": "support_fraction_over_threshold" if voxel_count > 0 else "unavailable_empty_support",
            }
        )
    return out


def convert_map_signals_to_roi_rows(
    *,
    label_rows: Sequence[Dict[str, Any]],
    mean_signals: Sequence[Optional[float]],
    mean_abs_signals: Optional[Sequence[Optional[float]]],
    support_metrics: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    support_by_index = {int(item["map_index"]): item for item in support_metrics}
    rows: List[Dict[str, Any]] = []
    for label_row in label_rows:
        map_index = int(label_row["map_index"])
        support = support_by_index.get(map_index, {})
        mean = _safe_float(mean_signals[map_index]) if map_index < len(mean_signals) else None
        mean_abs = None
        mean_abs_state = "unavailable"
        if mean_abs_signals is not None and map_index < len(mean_abs_signals):
            mean_abs = _safe_float(mean_abs_signals[map_index])
            mean_abs_state = "exact_abs_input_extraction" if mean_abs is not None else "unavailable"
        score = mean_abs if mean_abs is not None else abs(mean) if mean is not None else None
        rows.append(
            {
                **dict(label_row),
                "mean": mean,
                "mean_abs": mean_abs,
                "max_abs": support.get("max_abs"),
                "voxel_count": int(support.get("voxel_count") or 0),
                "active_voxel_fraction": support.get("active_voxel_fraction"),
                "score": score,
                "mean_abs_state": mean_abs_state,
                "max_abs_state": support.get("max_abs_state", "unavailable"),
                "active_voxel_fraction_state": support.get("active_voxel_fraction_state", "unavailable"),
            }
        )
    rows.sort(key=lambda item: (-(item.get("score") or 0.0), -abs(item.get("mean") or 0.0), item.get("map_index") or 0))
    return rows


def build_full_roi_rows_from_maps(roi_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    stable_rows = sorted(list(roi_rows or []), key=lambda item: ((item.get("map_index") or 0), item.get("roi_id") or 0))
    full_rows = build_full_roi_rows(stable_rows)
    for row, source in zip(full_rows, stable_rows):
        for key in ("map_index", "source_label", "score", "mean_abs_state", "max_abs_state", "active_voxel_fraction_state"):
            row[key] = source.get(key)
    return full_rows


def build_roi_value_vector_from_maps(roi_rows: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    stable_rows = sorted(list(roi_rows or []), key=lambda item: ((item.get("map_index") or 0), item.get("roi_id") or 0))
    vector = build_roi_value_vector(stable_rows)
    label_order: List[Dict[str, Any]] = []
    for row, source in zip(vector, stable_rows):
        for key in ("map_index", "source_label", "score", "mean_abs_state", "max_abs_state", "active_voxel_fraction_state"):
            row[key] = source.get(key)
        label_order.append(
            {
                "rank": row["rank"],
                "map_index": source.get("map_index"),
                "roi_id": row.get("roi_id"),
                "roi_key": row["roi_key"],
                "roi_name": row["roi_name"],
                "canonical_label": row["canonical_label"],
            }
        )
    return vector, label_order


def build_nilearn_maps_roi_summary(
    *,
    case_id: str,
    input_path: str,
    atlas_path: str,
    atlas_labels_path: Optional[str],
    work_dir: str | Path,
    top_k: int,
    roi_mask_img_path: Optional[str],
    roi_maps_keep_masked_maps: bool,
    roi_maps_resampling_policy: str,
    roi_use_abs_input_for_mean_abs: bool,
) -> Dict[str, Any]:
    audit: Dict[str, Any] = {
        "roi_backend_requested": "nilearn_maps",
        "roi_backend_selected": "nilearn_maps",
        "input_path": str(Path(input_path).resolve()),
        "atlas_path": str(Path(atlas_path).resolve()),
        "atlas_labels_path": str(Path(atlas_labels_path).resolve()) if atlas_labels_path else None,
        "roi_use_abs_input_for_mean_abs": bool(roi_use_abs_input_for_mean_abs),
        "top_k": int(top_k),
        "top_k_sort_basis": "mean_abs_desc_then_abs_mean_desc_then_map_index_asc" if roi_use_abs_input_for_mean_abs else "abs_mean_desc_then_map_index_asc",
    }

    atlas_detection = detect_atlas_representation(atlas_path)
    audit["atlas_detection"] = atlas_detection
    if atlas_detection["atlas_representation"] != "maps":
        raise NilearnMapsBackendError(
            "atlas_not_maps",
            f"atlas is not a 4D maps atlas: {atlas_path}",
            {"atlas_detection": atlas_detection},
        )

    input_img, input_data = _load_single_volume_nifti(input_path)
    maps_img = nib.load(str(atlas_path))
    mask_img, mask_audit = maybe_apply_mask(roi_mask_img_path)
    audit["mask"] = mask_audit

    aligned_input, aligned_maps, aligned_mask, alignment_audit = _align_inputs(
        input_img=input_img,
        maps_img=maps_img,
        mask_img=mask_img,
        resampling_policy=roi_maps_resampling_policy,
    )
    audit["alignment"] = alignment_audit

    masker, masker_audit = build_nifti_maps_masker(
        maps_img=aligned_maps,
        mask_img=aligned_mask,
        keep_masked_maps=roi_maps_keep_masked_maps,
    )
    audit["masker"] = masker_audit

    mean_signals = extract_map_signals(masker, aligned_input)
    mean_abs_signals = None
    abs_img = None
    if roi_use_abs_input_for_mean_abs:
        mean_abs_signals, abs_img = extract_map_signals_abs(masker, aligned_input)

    aligned_input_data = np.asarray(aligned_input.get_fdata(dtype=np.float32))
    aligned_input_data = np.squeeze(aligned_input_data)
    if aligned_input_data.ndim != 3:
        raise NilearnMapsBackendError("unexpected_aligned_input_shape", f"expected aligned 3D input, got shape={aligned_input_data.shape}")
    aligned_maps_data = np.asarray(aligned_maps.get_fdata(dtype=np.float32))
    if aligned_maps_data.ndim != 4:
        raise NilearnMapsBackendError("unexpected_aligned_maps_shape", f"expected aligned 4D maps atlas, got shape={aligned_maps_data.shape}")
    aligned_mask_data = None
    if aligned_mask is not None:
        aligned_mask_data = np.asarray(aligned_mask.get_fdata(dtype=np.float32))
        aligned_mask_data = np.squeeze(aligned_mask_data)

    threshold_value = compute_threshold_value(aligned_input_data, "auto", None)
    support_metrics = _compute_support_metrics(
        input_data=aligned_input_data,
        maps_data=aligned_maps_data,
        threshold_value=threshold_value,
        mask_data=aligned_mask_data,
    )

    label_rows, label_audit = resolve_map_labels(
        maps_count=int(aligned_maps_data.shape[-1]),
        labels_path=atlas_labels_path,
    )
    audit["label_resolution"] = label_audit
    if not label_rows:
        raise NilearnMapsBackendError("missing_map_labels", "could not resolve map labels for nilearn_maps backend")

    roi_rows_all = convert_map_signals_to_roi_rows(
        label_rows=label_rows,
        mean_signals=mean_signals,
        mean_abs_signals=mean_abs_signals,
        support_metrics=support_metrics,
    )
    roi_rows_top = [dict(item) for item in roi_rows_all[: max(0, int(top_k))]]
    full_roi_rows = build_full_roi_rows_from_maps(roi_rows_all)
    full_roi_vector, vector_label_order = build_roi_value_vector_from_maps(roi_rows_all)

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
        "threshold_value_for_active_fraction": _safe_float(threshold_value),
        "active_voxel_fraction_definition": "fraction_of_support_voxels_with_abs_input_ge_threshold_or_nonzero_when_threshold_is_zero",
        "max_abs_definition": "exact_abs_max_over_boolean_map_support",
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
            "atlas_resampled_shape": list(aligned_maps_data.shape),
            "threshold_value": _safe_float(threshold_value),
        },
    }
