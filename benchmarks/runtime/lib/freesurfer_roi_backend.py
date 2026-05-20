#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import nibabel as nib
import numpy as np

from runtime_common import (
    REPO_ROOT,
    aliases_for_label,
    build_full_roi_rows,
    build_roi_value_vector,
    file_sha256,
    normalize_label,
    parse_boolish,
    read_json,
    write_json,
)

DEFAULT_SUBJECTS_DIR = REPO_ROOT / "benchmarks" / "cache" / "freesurfer_subjects"
DEFAULT_TIMEOUT_SECONDS = 60 * 60 * 12


class FreeSurferBackendError(RuntimeError):
    def __init__(self, reason: str, message: str, details: Optional[Dict[str, Any]] = None) -> None:
        super().__init__(message)
        self.reason = reason
        self.details = details or {}


def _existing_path(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    candidate = Path(path).expanduser()
    if candidate.exists():
        return str(candidate.resolve())
    repo_candidate = (REPO_ROOT / path).resolve()
    if repo_candidate.exists():
        return str(repo_candidate)
    return None


def _append_trace(trace: List[Dict[str, Any]], stage: str, status: str, **extra: Any) -> None:
    item = {"stage": stage, "status": status}
    item.update(extra)
    trace.append(item)


def _clean_subject_component(value: str) -> str:
    text = "".join(ch if ch.isalnum() or ch in {"_", "-", "."} else "_" for ch in str(value or ""))
    return text.strip("._-") or "unknown"


def _row_value(row: Dict[str, Any], *keys: str) -> str:
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return str(value)
    return ""


def detect_case_t1_path(row: Dict[str, Any]) -> Tuple[Optional[str], Dict[str, Any]]:
    candidate_keys = [
        "t1_path",
        "structural_path",
        "anatomical_path",
        "freesurfer_t1_path",
        "resolved_t1_path",
        "resolved_structural_path",
        "resolved_anatomical_path",
    ]
    for key in candidate_keys:
        resolved = _existing_path(row.get(key))
        if resolved:
            return resolved, {"source": f"manifest:{key}", "candidate_key": key}

    sidecar_candidates = []
    for key in ("input_metadata_path", "metadata_path", "sidecar_path"):
        resolved = _existing_path(row.get(key))
        if resolved:
            sidecar_candidates.append((resolved, key))
    input_path = _existing_path(_row_value(row, "resolved_input_path", "local_source_path", "input_path"))
    if input_path:
        input_sidecars = [
            Path(input_path).with_suffix(".json"),
            Path(str(Path(input_path).with_suffix("")) + ".json"),
        ]
        for sidecar in input_sidecars:
            if sidecar.exists():
                sidecar_candidates.append((str(sidecar.resolve()), "derived_input_sidecar"))
    seen = set()
    for sidecar_path, source_key in sidecar_candidates:
        if sidecar_path in seen:
            continue
        seen.add(sidecar_path)
        try:
            payload = read_json(sidecar_path)
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        for key in candidate_keys:
            resolved = _existing_path(payload.get(key))
            if resolved:
                return resolved, {"source": f"sidecar:{source_key}", "candidate_key": key, "sidecar_path": sidecar_path}

    return None, {"source": "missing_t1", "candidate_keys": candidate_keys}


def derive_freesurfer_subject_id(case_id: str, t1_path: str, row: Optional[Dict[str, Any]] = None) -> str:
    explicit = ""
    if row:
        explicit = _row_value(row, "freesurfer_subject_id", "subject_id")
    if explicit:
        return _clean_subject_component(explicit)
    digest = hashlib.sha1(f"{case_id}|{file_sha256(t1_path)}".encode("utf-8")).hexdigest()[:10]
    return _clean_subject_component(f"{case_id}_fs_{digest}")


def freesurfer_is_available() -> Tuple[bool, Dict[str, Any]]:
    commands = {name: shutil.which(name) for name in ("recon-all", "mri_segstats", "mri_vol2vol")}
    fs_home = os.environ.get("FREESURFER_HOME") or ""
    missing = [name for name, path in commands.items() if not path]
    return (not missing), {"commands": commands, "freesurfer_home": fs_home or None, "missing_commands": missing}


def _command_log_paths(log_dir: Path, prefix: str) -> Dict[str, Path]:
    log_dir.mkdir(parents=True, exist_ok=True)
    return {
        "stdout": log_dir / f"{prefix}.stdout.log",
        "stderr": log_dir / f"{prefix}.stderr.log",
        "meta": log_dir / f"{prefix}.meta.json",
    }


def _run_command(
    cmd: Sequence[str],
    *,
    env: Optional[Dict[str, str]] = None,
    log_dir: Path,
    log_prefix: str,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    paths = _command_log_paths(log_dir, log_prefix)
    merged_env = os.environ.copy()
    if env:
        merged_env.update({key: str(value) for key, value in env.items()})
    with open(paths["stdout"], "w", encoding="utf-8") as stdout_handle, open(paths["stderr"], "w", encoding="utf-8") as stderr_handle:
        completed = subprocess.run(
            [str(part) for part in cmd],
            stdout=stdout_handle,
            stderr=stderr_handle,
            env=merged_env,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    meta = {
        "cmd": [str(part) for part in cmd],
        "returncode": completed.returncode,
        "timeout_seconds": timeout_seconds,
        "stdout_log": str(paths["stdout"]),
        "stderr_log": str(paths["stderr"]),
    }
    write_json(paths["meta"], meta)
    meta["meta_log"] = str(paths["meta"])
    return meta


def _subject_complete(subject_dir: Path) -> Tuple[bool, List[str]]:
    required = [
        subject_dir / "mri" / "orig.mgz",
        subject_dir / "mri" / "aseg.mgz",
        subject_dir / "mri" / "aparc+aseg.mgz",
    ]
    missing = [str(path) for path in required if not path.exists()]
    return (not missing), missing


def ensure_freesurfer_subject(
    *,
    t1_path: str,
    subject_id: str,
    subjects_dir: str | os.PathLike[str],
    force_rebuild: bool = False,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    subjects_root = Path(subjects_dir).resolve()
    subject_dir = subjects_root / subject_id
    log_dir = subject_dir / "logs"
    if subject_dir.exists() and not force_rebuild:
        complete, missing = _subject_complete(subject_dir)
        if complete:
            return {
                "subject_id": subject_id,
                "subjects_dir": str(subjects_root),
                "subject_dir": str(subject_dir),
                "status": "cached",
                "missing_required_outputs": [],
                "recon_all_logs": {},
            }
        raise FreeSurferBackendError(
            "incomplete_freesurfer_subject",
            f"existing FreeSurfer subject is incomplete: {subject_dir}",
            {"subject_dir": str(subject_dir), "missing_required_outputs": missing},
        )

    if force_rebuild and subject_dir.exists():
        raise FreeSurferBackendError(
            "force_rebuild_requires_manual_cleanup",
            "force rebuild requested but an existing subject directory is present; remove it manually to avoid destructive automation",
            {"subject_dir": str(subject_dir)},
        )

    subject_dir.mkdir(parents=True, exist_ok=True)
    env = {"SUBJECTS_DIR": str(subjects_root)}
    meta = _run_command(
        ["recon-all", "-i", str(t1_path), "-s", subject_id, "-all"],
        env=env,
        log_dir=log_dir,
        log_prefix="recon-all",
        timeout_seconds=timeout_seconds,
    )
    if meta["returncode"] != 0:
        raise FreeSurferBackendError(
            "recon_all_failed",
            f"recon-all failed for subject_id={subject_id}",
            {"subject_dir": str(subject_dir), "recon_all_logs": meta},
        )
    complete, missing = _subject_complete(subject_dir)
    if not complete:
        raise FreeSurferBackendError(
            "recon_all_incomplete_outputs",
            f"recon-all finished without required outputs for subject_id={subject_id}",
            {"subject_dir": str(subject_dir), "missing_required_outputs": missing, "recon_all_logs": meta},
        )
    return {
        "subject_id": subject_id,
        "subjects_dir": str(subjects_root),
        "subject_dir": str(subject_dir),
        "status": "built",
        "missing_required_outputs": [],
        "recon_all_logs": meta,
    }


def choose_freesurfer_segmentation(subject_dir: str | os.PathLike[str], mode: str = "aparc_aseg") -> Dict[str, Any]:
    subject_root = Path(subject_dir)
    candidates = {
        "aparc_aseg": subject_root / "mri" / "aparc+aseg.mgz",
        "aseg": subject_root / "mri" / "aseg.mgz",
    }
    preferred = "aparc_aseg" if mode == "aparc_aseg" else "aseg"
    ordered = [preferred] + [name for name in ("aparc_aseg", "aseg") if name != preferred]
    for name in ordered:
        path = candidates[name]
        if path.exists():
            return {"segmentation_mode": name, "segmentation_path": str(path.resolve())}
    raise FreeSurferBackendError(
        "missing_freesurfer_segmentation",
        f"no usable FreeSurfer segmentation found in {subject_root}",
        {"candidate_paths": {key: str(value) for key, value in candidates.items()}},
    )


def _image_geom(path: str) -> Dict[str, Any]:
    img = nib.load(path)
    affine = np.asarray(img.affine)
    zooms = tuple(float(x) for x in img.header.get_zooms()[: len(img.shape)])
    return {"shape": tuple(int(x) for x in img.shape), "affine": affine, "zooms": zooms}


def _geometry_matches(seg_path: str, input_path: str, atol: float = 1e-4) -> bool:
    seg_geom = _image_geom(seg_path)
    input_geom = _image_geom(input_path)
    if seg_geom["shape"] != input_geom["shape"]:
        return False
    return np.allclose(seg_geom["affine"], input_geom["affine"], atol=atol)


def _boolish_row(row: Dict[str, Any], key: str) -> bool:
    return parse_boolish(row.get(key), default=False)


def _needs_nearest_interpolation(row: Dict[str, Any], input_path: str) -> bool:
    if _boolish_row(row, "freesurfer_input_is_label") or _boolish_row(row, "target_is_label_map"):
        return True
    map_type = _row_value(row, "map_type", "carrier_group").lower()
    suffix = "".join(Path(input_path).suffixes).lower()
    return "label" in map_type or "mask" in map_type or suffix.endswith(".label.nii.gz")


def resample_input_for_segstats(
    *,
    row: Dict[str, Any],
    input_path: str,
    segmentation_path: str,
    work_dir: str | os.PathLike[str],
    target_requires_resample: str = "auto",
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    work_root = Path(work_dir)
    work_root.mkdir(parents=True, exist_ok=True)
    log_dir = work_root / "logs"
    mode = (target_requires_resample or "auto").lower()
    geometry_match = _geometry_matches(segmentation_path, input_path)
    if mode == "never":
        if not geometry_match:
            raise FreeSurferBackendError(
                "resample_required_but_forbidden",
                "input and segmentation geometry differ while freesurfer_target_requires_resample=never",
                {"input_path": input_path, "segmentation_path": segmentation_path},
            )
        return {
            "input_path_for_segstats": input_path,
            "resampled": False,
            "geometry_match": True,
            "interpolation": None,
            "vol2vol_logs": {},
        }
    if geometry_match and mode != "always":
        return {
            "input_path_for_segstats": input_path,
            "resampled": False,
            "geometry_match": True,
            "interpolation": None,
            "vol2vol_logs": {},
        }

    if not (
        _boolish_row(row, "freesurfer_allow_regheader")
        or _boolish_row(row, "freesurfer_target_same_space")
        or Path(input_path).resolve() == Path(_row_value(row, "t1_path", "resolved_t1_path", "structural_path", "anatomical_path")).expanduser().resolve()
    ):
        raise FreeSurferBackendError(
            "missing_trusted_alignment_hint",
            "input and FreeSurfer segmentation are not in identical geometry, and no trusted alignment hint was provided",
            {"input_path": input_path, "segmentation_path": segmentation_path},
        )

    interpolation = "nearest" if _needs_nearest_interpolation(row, input_path) else "trilin"
    digest = hashlib.sha1(f"{input_path}|{segmentation_path}|{interpolation}".encode("utf-8")).hexdigest()[:12]
    suffix = ".nii.gz" if "".join(Path(input_path).suffixes).lower().endswith(".nii.gz") else Path(input_path).suffix or ".nii.gz"
    out_path = work_root / f"segstats_input_{digest}{suffix}"
    if out_path.exists():
        return {
            "input_path_for_segstats": str(out_path),
            "resampled": True,
            "geometry_match": geometry_match,
            "interpolation": interpolation,
            "vol2vol_logs": {"cache_hit": True},
        }

    meta = _run_command(
        [
            "mri_vol2vol",
            "--mov",
            str(input_path),
            "--targ",
            str(segmentation_path),
            "--o",
            str(out_path),
            "--regheader",
            "--interp",
            interpolation,
        ],
        log_dir=log_dir,
        log_prefix=f"mri_vol2vol_{digest}",
        timeout_seconds=timeout_seconds,
    )
    if meta["returncode"] != 0 or not out_path.exists():
        raise FreeSurferBackendError(
            "mri_vol2vol_failed",
            "mri_vol2vol failed to resample input for segstats",
            {"input_path": input_path, "segmentation_path": segmentation_path, "output_path": str(out_path), "vol2vol_logs": meta},
        )
    return {
        "input_path_for_segstats": str(out_path),
        "resampled": True,
        "geometry_match": geometry_match,
        "interpolation": interpolation,
        "vol2vol_logs": meta,
    }


def _write_abs_volume(source_path: str, out_path: Path) -> str:
    if out_path.exists():
        return str(out_path)
    img = nib.load(source_path)
    data = np.asarray(img.get_fdata(dtype=np.float32))
    abs_img = nib.Nifti1Image(np.abs(data).astype(np.float32), img.affine, img.header)
    abs_img.to_filename(str(out_path))
    return str(out_path)


def run_mri_segstats(
    *,
    segmentation_path: str,
    target_volume_path: str,
    summary_path: str | os.PathLike[str],
    work_dir: str | os.PathLike[str],
    exclude_id_zero: bool = True,
    use_ctab_default: bool = True,
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    summary_file = Path(summary_path)
    if summary_file.exists():
        return {"summary_path": str(summary_file), "logs": {"cache_hit": True}}
    cmd = [
        "mri_segstats",
        "--seg",
        str(segmentation_path),
        "--in",
        str(target_volume_path),
        "--sum",
        str(summary_file),
    ]
    if exclude_id_zero:
        cmd.extend(["--excludeid", "0"])
    if use_ctab_default:
        cmd.append("--ctab-default")
    meta = _run_command(
        cmd,
        log_dir=Path(work_dir) / "logs",
        log_prefix=summary_file.stem,
        timeout_seconds=timeout_seconds,
    )
    if meta["returncode"] != 0 or not summary_file.exists():
        raise FreeSurferBackendError(
            "mri_segstats_failed",
            "mri_segstats failed",
            {"summary_path": str(summary_file), "logs": meta},
        )
    return {"summary_path": str(summary_file), "logs": meta}


def parse_mri_segstats_summary(summary_path: str | os.PathLike[str]) -> List[Dict[str, Any]]:
    path = Path(summary_path)
    if not path.exists():
        raise FreeSurferBackendError("missing_segstats_summary", f"summary not found: {path}", {"summary_path": str(path)})
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    headers: List[str] = []
    rows: List[Dict[str, Any]] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("# ColHeaders"):
            headers = stripped.split()[2:]
            continue
        if stripped.startswith("#"):
            continue
        parts = stripped.split()
        if not parts:
            continue
        if headers and len(parts) >= len(headers):
            row = dict(zip(headers[:-1], parts[: len(headers) - 1]))
            row[headers[-1]] = " ".join(parts[len(headers) - 1 :])
        else:
            if len(parts) < 6:
                continue
            row = {
                "Index": parts[0],
                "SegId": parts[1],
                "NVoxels": parts[2],
                "Volume_mm3": parts[3],
                "StructName": parts[-1],
            }
            numeric_tail = parts[4:-1]
            fallback_names = ["Mean", "StdDev", "Min", "Max", "Range"]
            for key, value in zip(fallback_names, numeric_tail):
                row[key] = value
        normalized = {
            "index": _to_int(row.get("Index") or row.get("IndexNo")),
            "seg_id": _to_int(row.get("SegId") or row.get("SegID") or row.get("Id")),
            "seg_name": str(row.get("StructName") or row.get("SegName") or row.get("Label") or "").strip(),
            "n_voxels": _to_int(row.get("NVoxels") or row.get("Nvoxels") or row.get("NumberOfVoxels")),
            "volume_mm3": _to_float(row.get("Volume_mm3") or row.get("Volume-mm3") or row.get("Volume")),
            "intensity_mean": _to_float(row.get("Mean") or row.get("Avg") or row.get("Average")),
            "intensity_std": _to_float(row.get("StdDev") or row.get("Std") or row.get("Sigma")),
            "intensity_min": _to_float(row.get("Min")),
            "intensity_max": _to_float(row.get("Max")),
            "intensity_range": _to_float(row.get("Range")),
            "raw_columns": row,
        }
        if normalized["seg_id"] is None:
            continue
        rows.append(normalized)
    if not rows:
        raise FreeSurferBackendError(
            "segstats_summary_parse_failed",
            f"no usable segstats rows found in {path}",
            {"summary_path": str(path)},
        )
    return rows


def _to_float(value: Any) -> Optional[float]:
    try:
        if value in (None, ""):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value: Any) -> Optional[int]:
    try:
        if value in (None, ""):
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def convert_segstats_to_roi_rows(
    raw_rows: Sequence[Dict[str, Any]],
    *,
    abs_rows: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    abs_by_id = {int(row["seg_id"]): row for row in abs_rows or [] if row.get("seg_id") is not None}
    converted: List[Dict[str, Any]] = []
    for row in raw_rows:
        seg_id = row.get("seg_id")
        if seg_id is None:
            continue
        label = str(row.get("seg_name") or f"seg_{seg_id}")
        norm = normalize_label(label)
        abs_row = abs_by_id.get(int(seg_id))
        mean = _to_float(row.get("intensity_mean"))
        mean_abs = _to_float(abs_row.get("intensity_mean")) if abs_row else (abs(mean) if mean is not None else None)
        intensity_min = _to_float(row.get("intensity_min"))
        intensity_max = _to_float(row.get("intensity_max"))
        converted.append(
            {
                "roi_id": int(seg_id),
                "seg_id": int(seg_id),
                "roi_name": label,
                "source_label": label,
                "seg_name": label,
                "canonical_label": norm["canonical_label"],
                "region_family": norm["region_family"],
                "hemisphere": norm["hemisphere"],
                "label_aliases": aliases_for_label(label),
                "mean": mean,
                "mean_abs": mean_abs,
                "max_abs": max(abs(value) for value in (intensity_min, intensity_max) if value is not None) if any(value is not None for value in (intensity_min, intensity_max)) else mean_abs,
                "voxel_count": int(row.get("n_voxels") or 0),
                "active_voxel_fraction": None,
                "volume_mm3": _to_float(row.get("volume_mm3")),
                "intensity_std": _to_float(row.get("intensity_std")),
                "intensity_min": intensity_min,
                "intensity_max": intensity_max,
                "intensity_range": _to_float(row.get("intensity_range")),
                "score": mean_abs,
            }
        )
    converted.sort(key=lambda item: (-(item.get("mean_abs") or 0.0), -(item.get("volume_mm3") or 0.0), item.get("seg_id") or 0))
    return converted


def build_full_roi_rows_from_segstats(roi_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    full_rows = build_full_roi_rows(roi_rows)
    for row, source in zip(full_rows, roi_rows):
        for key in ("seg_id", "source_label", "seg_name", "volume_mm3", "intensity_std", "intensity_min", "intensity_max", "intensity_range", "score"):
            row[key] = source.get(key)
    return full_rows


def build_roi_value_vector_from_segstats(roi_rows: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    stable_rows = sorted(list(roi_rows or []), key=lambda item: ((item.get("seg_id") or item.get("roi_id") or 0), item.get("canonical_label") or ""))
    vector = build_roi_value_vector(stable_rows)
    label_order = []
    for item, source in zip(vector, stable_rows):
        item["seg_id"] = source.get("seg_id")
        item["source_label"] = source.get("source_label")
        item["seg_name"] = source.get("seg_name")
        item["volume_mm3"] = source.get("volume_mm3")
        item["intensity_std"] = source.get("intensity_std")
        item["intensity_min"] = source.get("intensity_min")
        item["intensity_max"] = source.get("intensity_max")
        item["intensity_range"] = source.get("intensity_range")
        item["score"] = source.get("score")
        label_order.append(
            {
                "rank": item["rank"],
                "roi_key": item["roi_key"],
                "seg_id": source.get("seg_id"),
                "roi_name": item["roi_name"],
                "canonical_label": item["canonical_label"],
            }
        )
    return vector, label_order


def build_freesurfer_roi_summary(
    *,
    row: Dict[str, Any],
    case_id: str,
    input_path: str,
    top_k: int,
    roi_backend: str,
    roi_backend_fallback: bool,
    freesurfer_subjects_dir: Optional[str],
    freesurfer_segmentation_mode: str,
    freesurfer_force_rebuild: bool,
    freesurfer_strict: bool,
    freesurfer_keep_intermediates: bool,
    freesurfer_use_abs_input_for_mean_abs: bool,
    freesurfer_target_requires_resample: str,
    trace_log: List[Dict[str, Any]],
    warnings: List[str],
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
) -> Dict[str, Any]:
    subjects_dir = str(Path(freesurfer_subjects_dir or DEFAULT_SUBJECTS_DIR).resolve())
    audit: Dict[str, Any] = {
        "roi_backend_requested": roi_backend,
        "roi_backend_selected": "freesurfer",
        "roi_backend_fallback_enabled": bool(roi_backend_fallback),
        "freesurfer_subjects_dir": subjects_dir,
        "freesurfer_segmentation_mode_requested": freesurfer_segmentation_mode,
    }
    t1_path, t1_audit = detect_case_t1_path(row)
    audit["t1_detection"] = t1_audit
    audit["t1_path"] = t1_path
    if not t1_path:
        raise FreeSurferBackendError("missing_t1", "No T1 path found for case", audit)
    _append_trace(trace_log, "detect_case_t1_path", "ok", t1_path=t1_path, source=t1_audit.get("source"))

    available, availability = freesurfer_is_available()
    audit["freesurfer_environment"] = availability
    if not available:
        raise FreeSurferBackendError("freesurfer_unavailable", "FreeSurfer commands are unavailable", audit)

    subject_id = derive_freesurfer_subject_id(case_id, t1_path, row=row)
    audit["subject_id"] = subject_id
    ensure = ensure_freesurfer_subject(
        t1_path=t1_path,
        subject_id=subject_id,
        subjects_dir=subjects_dir,
        force_rebuild=freesurfer_force_rebuild,
        timeout_seconds=timeout_seconds,
    )
    audit["subject"] = ensure
    _append_trace(trace_log, "ensure_freesurfer_subject", "ok", subject_id=subject_id, cache_status=ensure.get("status"), subject_dir=ensure.get("subject_dir"))

    seg = choose_freesurfer_segmentation(ensure["subject_dir"], mode=freesurfer_segmentation_mode)
    audit["segmentation"] = seg
    _append_trace(trace_log, "choose_freesurfer_segmentation", "ok", segmentation_mode=seg["segmentation_mode"], segmentation_path=seg["segmentation_path"])

    work_dir = Path(ensure["subject_dir"]) / "bench_roi_summary"
    work_dir.mkdir(parents=True, exist_ok=True)
    aligned = resample_input_for_segstats(
        row=row,
        input_path=input_path,
        segmentation_path=seg["segmentation_path"],
        work_dir=work_dir,
        target_requires_resample=freesurfer_target_requires_resample,
        timeout_seconds=timeout_seconds,
    )
    audit["alignment"] = aligned
    _append_trace(
        trace_log,
        "resample_input_for_segstats",
        "ok",
        input_path_for_segstats=aligned["input_path_for_segstats"],
        resampled=aligned["resampled"],
        interpolation=aligned["interpolation"],
    )

    summary_raw = work_dir / "segstats_raw.summary.txt"
    raw_run = run_mri_segstats(
        segmentation_path=seg["segmentation_path"],
        target_volume_path=aligned["input_path_for_segstats"],
        summary_path=summary_raw,
        work_dir=work_dir,
        timeout_seconds=timeout_seconds,
    )
    audit["segstats_raw"] = raw_run
    _append_trace(trace_log, "run_mri_segstats_raw", "ok", summary_path=raw_run["summary_path"])
    raw_rows = parse_mri_segstats_summary(raw_run["summary_path"])

    abs_rows = None
    abs_input_path = None
    if freesurfer_use_abs_input_for_mean_abs:
        abs_input_path = _write_abs_volume(aligned["input_path_for_segstats"], work_dir / "segstats_abs_input.nii.gz")
        abs_summary = work_dir / "segstats_abs.summary.txt"
        abs_run = run_mri_segstats(
            segmentation_path=seg["segmentation_path"],
            target_volume_path=abs_input_path,
            summary_path=abs_summary,
            work_dir=work_dir,
            timeout_seconds=timeout_seconds,
        )
        abs_rows = parse_mri_segstats_summary(abs_run["summary_path"])
        audit["segstats_abs"] = abs_run
        audit["abs_input_path"] = abs_input_path
        _append_trace(trace_log, "run_mri_segstats_abs", "ok", summary_path=abs_run["summary_path"], abs_input_path=abs_input_path)

    roi_rows_all = convert_segstats_to_roi_rows(raw_rows, abs_rows=abs_rows)
    roi_rows_top = [dict(row) for row in roi_rows_all[: max(0, int(top_k))]]
    full_roi_rows = build_full_roi_rows_from_segstats(roi_rows_all)
    full_roi_vector, vector_label_order = build_roi_value_vector_from_segstats(roi_rows_all)
    audit["vector_label_order_path"] = str(work_dir / "full_roi_vector_label_order.json")
    write_json(audit["vector_label_order_path"], {"case_id": case_id, "vector_label_order": vector_label_order})

    if not freesurfer_keep_intermediates:
        audit["intermediate_policy"] = "kept_cached_subject_outputs_and_segstats_summaries_only"

    return {
        "roi_rows": roi_rows_top,
        "all_roi_rows": roi_rows_all,
        "full_roi_rows": full_roi_rows,
        "full_roi_vector": full_roi_vector,
        "audit": audit,
        "vector_label_order": vector_label_order,
        "summary": {
            "n_ranked_rois": len(roi_rows_all),
            "top_roi_names": [row["roi_name"] for row in roi_rows_top],
            "top_canonical_labels": [row["canonical_label"] for row in roi_rows_top],
        },
    }
