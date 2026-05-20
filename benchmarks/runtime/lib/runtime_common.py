#!/usr/bin/env python3
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

BENCHMARKS_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BENCHMARKS_DIR.parent
LIB_DIR = Path(__file__).resolve().parent

for candidate in (str(LIB_DIR), str(BENCHMARKS_DIR), str(REPO_ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

import nibabel as nib
import numpy as np
import pandas as pd
from nilearn.image import resample_to_img

ATLAS_CENTRIC_TASKS = {"roi_quant", "annotation", "lateralization"}

LEFT_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"(?:^|[_\-\s])(left|lh|l)(?:$|[_\-\s])",
        r"^ctx-lh-",
        r"^lh_",
        r"_lh_",
        r"_lh$",
        r"_l$",
        r"\bleft\b",
    )
]
RIGHT_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        r"(?:^|[_\-\s])(right|rh|r)(?:$|[_\-\s])",
        r"^ctx-rh-",
        r"^rh_",
        r"_rh_",
        r"_rh$",
        r"_r$",
        r"\bright\b",
    )
]


def load_manifest(manifest_path: str | os.PathLike[str]) -> pd.DataFrame:
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"manifest not found: {path}")
    df = pd.read_csv(path, dtype=str).fillna("")
    if "case_id" not in df.columns:
        raise ValueError(f"manifest missing required column: case_id ({path})")
    return df


def get_case_row(df: pd.DataFrame, case_id: str) -> Dict[str, str]:
    sub = df[df["case_id"] == case_id]
    if sub.empty:
        raise KeyError(f"case_id not found in manifest: {case_id}")
    if len(sub) > 1:
        raise ValueError(f"case_id is not unique in manifest: {case_id}")
    return {k: str(v) if v is not None else "" for k, v in sub.iloc[0].to_dict().items()}


def ensure_parent(path: str | os.PathLike[str]) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path: str | os.PathLike[str], obj: Any) -> None:
    p = ensure_parent(path)
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_json(path: str | os.PathLike[str]) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def file_sha256(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    resolved = _existing_path(str(path)) or str(path)
    with open(resolved, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_case_ids(path: str | os.PathLike[str]) -> List[str]:
    case_ids: List[str] = []
    seen = set()
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        case_id = raw.strip()
        if not case_id or case_id.startswith("#"):
            continue
        if case_id not in seen:
            case_ids.append(case_id)
            seen.add(case_id)
    return case_ids


def _existing_path(path: Optional[str]) -> Optional[str]:
    if not path:
        return None
    candidate = Path(path).expanduser()
    if candidate.exists():
        return str(candidate.resolve())
    repo_candidate = (REPO_ROOT / path).resolve()
    if repo_candidate.exists():
        return str(repo_candidate)
    text = str(path)
    legacy_prefixes = {
        "benchmarks/assets/": "benchmarks/data/assets/",
        "benchmarks/gold/": "benchmarks/data/gold/",
        "benchmarks/manifests/": "benchmarks/data/manifests/",
    }
    for old, new in legacy_prefixes.items():
        if text.startswith(old):
            mapped = (REPO_ROOT / text.replace(old, new, 1)).resolve()
            if mapped.exists():
                return str(mapped)
        absolute_old = str((REPO_ROOT / old).resolve())
        if text.startswith(absolute_old):
            suffix = text[len(absolute_old) :].lstrip("/\\")
            mapped = (REPO_ROOT / new / suffix).resolve()
            if mapped.exists():
                return str(mapped)
    return None


def _read_atlas_name_from_labels(labels_path: Optional[str]) -> Optional[str]:
    if not labels_path:
        return None
    path = Path(labels_path)
    if not path.exists():
        return None
    if "".join(path.suffixes).lower().endswith(".json"):
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if isinstance(obj, dict):
            atlas_name = obj.get("atlas_name")
            if atlas_name:
                return str(atlas_name)
    return None


def _candidate_atlas_files(atlas: str) -> List[Tuple[Path, Optional[Path]]]:
    atlas_key = (atlas or "").strip().lower()
    candidates: List[Tuple[Path, Optional[Path]]] = []
    known = {
        "schaefer": (
            REPO_ROOT / "benchmarks/data/assets/atlases/schaefer_2018/schaefer_100_7net_2mm/atlas.nii.gz",
            REPO_ROOT / "benchmarks/data/assets/atlases/schaefer_2018/schaefer_100_7net_2mm/labels.json",
        ),
        "schaefer_100_7net_2mm": (
            REPO_ROOT / "benchmarks/data/assets/atlases/schaefer_2018/schaefer_100_7net_2mm/atlas.nii.gz",
            REPO_ROOT / "benchmarks/data/assets/atlases/schaefer_2018/schaefer_100_7net_2mm/labels.json",
        ),
        "aal": (
            REPO_ROOT / "benchmarks/data/assets/atlases/schaefer_2018/schaefer_100_7net_2mm/atlas.nii.gz",
            REPO_ROOT / "benchmarks/data/assets/atlases/schaefer_2018/schaefer_100_7net_2mm/labels.json",
        ),
    }
    if atlas_key in known:
        candidates.append(known[atlas_key])
    for atlas_img in sorted((REPO_ROOT / "benchmarks/data/assets/atlases").glob("**/atlas.nii.gz")):
        label = None
        for sibling in (
            atlas_img.with_name("labels.json"),
            atlas_img.with_name("labels.csv"),
            atlas_img.with_name("labels.tsv"),
            atlas_img.with_name("labels.txt"),
        ):
            if sibling.exists():
                label = sibling
                break
        score_name = str(atlas_img).lower()
        if atlas_key and atlas_key in score_name:
            candidates.insert(0, (atlas_img, label))
        else:
            candidates.append((atlas_img, label))
    unique: List[Tuple[Path, Optional[Path]]] = []
    seen = set()
    for atlas_img, label in candidates:
        key = (str(atlas_img), str(label) if label else "")
        if key in seen:
            continue
        unique.append((atlas_img, label))
        seen.add(key)
    return unique


def resolve_atlas_resources(
    atlas: str,
    atlas_image: Optional[str] = None,
    atlas_labels: Optional[str] = None,
) -> Dict[str, Optional[str]]:
    atlas_path = _existing_path(atlas_image)
    labels_path = _existing_path(atlas_labels)
    if atlas_path:
        if not labels_path:
            for sibling in (
                Path(atlas_path).with_name("labels.json"),
                Path(atlas_path).with_name("labels.csv"),
                Path(atlas_path).with_name("labels.tsv"),
                Path(atlas_path).with_name("labels.txt"),
            ):
                if sibling.exists():
                    labels_path = str(sibling.resolve())
                    break
        return {
            "requested_atlas": atlas,
            "resolved_atlas": _read_atlas_name_from_labels(labels_path) or Path(atlas_path).parent.name,
            "atlas_name": _read_atlas_name_from_labels(labels_path) or Path(atlas_path).parent.name,
            "atlas_image": atlas_path,
            "atlas_labels": labels_path,
            "resolution_source": "explicit_or_manifest",
        }

    for candidate_img, candidate_label in _candidate_atlas_files(atlas):
        if candidate_img.exists():
            label_str = str(candidate_label.resolve()) if candidate_label and candidate_label.exists() else None
            return {
                "requested_atlas": atlas,
                "resolved_atlas": _read_atlas_name_from_labels(label_str) or candidate_img.parent.name,
                "atlas_name": _read_atlas_name_from_labels(label_str) or candidate_img.parent.name,
                "atlas_image": str(candidate_img.resolve()),
                "atlas_labels": label_str,
                "resolution_source": "auto_search",
            }
    raise FileNotFoundError(
        f"could not resolve atlas resources for atlas={atlas!r}; provide --atlas-image and --atlas-labels explicitly"
    )


def resolve_case_atlas_resources(
    row: Dict[str, str],
    atlas: str,
    atlas_image: Optional[str] = None,
    atlas_labels: Optional[str] = None,
) -> Dict[str, Optional[str]]:
    explicit_image = atlas_image or row.get("atlas_path") or row.get("runtime_atlas_path")
    explicit_labels = atlas_labels or row.get("atlas_labels_path") or row.get("runtime_atlas_labels_path")
    try:
        resolved = resolve_atlas_resources(atlas=atlas, atlas_image=explicit_image, atlas_labels=explicit_labels)
    except FileNotFoundError:
        resolved = resolve_atlas_resources(atlas=atlas, atlas_image=atlas_image, atlas_labels=atlas_labels)
    if not resolved.get("atlas_labels"):
        raise FileNotFoundError(
            f"atlas labels file not found for case_id={row.get('case_id', '')}; provide --atlas-labels explicitly"
        )
    return resolved


def detect_atlas_representation(atlas_path: str | os.PathLike[str]) -> Dict[str, Any]:
    atlas_img = nib.load(str(atlas_path))
    shape = tuple(int(dim) for dim in atlas_img.shape)
    ndim = len(shape)
    decision_reason = "unknown_shape"
    representation = "unknown"
    data_dtype = str(atlas_img.get_data_dtype())

    if ndim == 4 and shape[-1] > 1:
        representation = "maps"
        decision_reason = "4d_multi_map_atlas"
    elif ndim == 3:
        try:
            proxy = np.asanyarray(atlas_img.dataobj)
            finite = proxy[np.isfinite(proxy)]
            finite = finite[: min(int(finite.size), 50000)] if finite.size else finite
            rounded = np.round(finite)
            is_integer_like = bool(finite.size) and np.allclose(finite, rounded)
            unique_count = int(np.unique(rounded).size) if finite.size else 0
            if is_integer_like and unique_count <= 2048:
                representation = "labels"
                decision_reason = "3d_integer_like_labelmap"
            else:
                representation = "unknown"
                decision_reason = "3d_non_integer_or_dense_values"
        except Exception as exc:
            representation = "unknown"
            decision_reason = f"inspection_failed:{type(exc).__name__}"
    elif ndim == 4 and shape[-1] <= 1:
        representation = "unknown"
        decision_reason = "4d_singleton_last_dim"

    return {
        "atlas_representation": representation,
        "atlas_ndim": ndim,
        "atlas_shape": list(shape),
        "atlas_path": str(Path(atlas_path).resolve()),
        "atlas_dtype": data_dtype,
        "decision_reason": decision_reason,
    }


def atlas_payload(atlas_info: Dict[str, Optional[str]]) -> Dict[str, Optional[str]]:
    return {
        "requested_atlas": atlas_info.get("requested_atlas"),
        "resolved_atlas": atlas_info.get("resolved_atlas"),
        "atlas": atlas_info.get("resolved_atlas"),
        "atlas_image": atlas_info.get("atlas_image"),
        "atlas_labels": atlas_info.get("atlas_labels"),
        "atlas_resolution_source": atlas_info.get("resolution_source"),
    }


def atlas_request_matches_resolution(atlas_info: Dict[str, Optional[str]]) -> bool:
    requested = (atlas_info.get("requested_atlas") or "").strip().lower()
    resolved = (atlas_info.get("resolved_atlas") or "").strip().lower()
    if not requested or not resolved:
        return False
    return requested == resolved


def atlas_warning_codes(atlas_info: Dict[str, Optional[str]]) -> List[str]:
    warnings: List[str] = []
    if atlas_info.get("resolution_source") != "explicit_or_manifest":
        warnings.append(f"atlas_resolution_source={atlas_info.get('resolution_source')}")
    if not atlas_request_matches_resolution(atlas_info):
        requested = atlas_info.get("requested_atlas") or "unknown"
        resolved = atlas_info.get("resolved_atlas") or "unknown"
        warnings.append(f"requested_atlas_mismatch_resolved_atlas:{requested}->{resolved}")
    return warnings


def read_atlas_labels(path: str | os.PathLike[str]) -> Dict[int, str]:
    label_path = Path(path)
    if not label_path.exists():
        raise FileNotFoundError(f"atlas labels not found: {label_path}")
    suffixes = "".join(label_path.suffixes).lower()
    if suffixes.endswith(".json"):
        obj = json.loads(label_path.read_text(encoding="utf-8"))
        if isinstance(obj, dict) and "labels" in obj and isinstance(obj["labels"], list):
            return {idx: str(name) for idx, name in enumerate(obj["labels"])}
        if isinstance(obj, dict):
            out: Dict[int, str] = {}
            for key, value in obj.items():
                try:
                    out[int(key)] = str(value)
                except Exception:
                    continue
            if out:
                return out
        raise ValueError(f"unsupported atlas label json structure: {label_path}")
    if suffixes.endswith(".csv") or suffixes.endswith(".tsv"):
        sep = "\t" if suffixes.endswith(".tsv") else ","
        df = pd.read_csv(label_path, sep=sep)
        return _labels_from_dataframe(df, label_path)
    with open(label_path, "r", encoding="utf-8-sig", newline="") as f:
        first = f.readline()
        f.seek(0)
        if "," in first:
            rows = list(csv.DictReader(f))
            if rows:
                return _labels_from_dataframe(pd.DataFrame(rows), label_path)
        mapping: Dict[int, str] = {}
        idx = 0
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            idx += 1
            parts = re.split(r"[\t,]", line, maxsplit=1)
            if len(parts) == 2 and parts[0].strip().isdigit():
                mapping[int(parts[0].strip())] = parts[1].strip()
            else:
                mapping[idx] = line
        if mapping:
            return mapping
    raise ValueError(f"could not parse atlas labels from: {label_path}")


def _labels_from_dataframe(df: pd.DataFrame, source: Path) -> Dict[int, str]:
    cols = {c.lower(): c for c in df.columns}
    id_col = None
    name_col = None
    for key in ("id", "index", "label", "region_id", "roi_id"):
        if key in cols:
            id_col = cols[key]
            break
    for key in ("name", "region", "label_name", "region_name", "roi_name"):
        if key in cols:
            name_col = cols[key]
            break
    if id_col is None or name_col is None:
        raise ValueError(f"atlas label table missing id/name columns: {source}")
    mapping: Dict[int, str] = {}
    for _, record in df.iterrows():
        try:
            mapping[int(record[id_col])] = str(record[name_col]).strip()
        except Exception:
            continue
    if not mapping:
        raise ValueError(f"atlas label table produced no usable rows: {source}")
    return mapping


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        x = float(value)
    except Exception:
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return x


def parse_boolish(value: Any, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    text = str(value).strip().lower()
    if not text:
        return default
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return default


def load_nifti_3d(path: str | os.PathLike[str]):
    image_path = Path(_existing_path(str(path)) or path)
    if not image_path.exists():
        raise FileNotFoundError(f"input image not found: {image_path}")
    img = nib.load(str(image_path))
    if isinstance(img, nib.Cifti2Image):
        raise ValueError(f"CIFTI input is not supported by the atlas-centric v2 volume runner: {image_path}")
    if isinstance(img, nib.GiftiImage):
        raise ValueError(f"GIFTI input is not supported by the atlas-centric v2 volume runner: {image_path}")
    data = np.asarray(img.get_fdata(dtype=np.float32))
    data = np.squeeze(data)
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"expected 3D NIfTI image after squeeze, got shape={data.shape} for {image_path}")
    finite = np.isfinite(data)
    if not np.all(finite):
        data = np.where(finite, data, 0.0)
    return img, data


def compute_threshold_value(data: np.ndarray, policy: str, value: Optional[float]) -> float:
    finite = np.abs(data[np.isfinite(data)])
    finite = finite[finite > 0]
    policy = (policy or "none").lower()
    if policy == "none" or finite.size == 0:
        return 0.0
    if policy == "fixed":
        if value is None:
            raise ValueError("threshold policy 'fixed' requires --threshold-value")
        return float(value)
    percentile = 95.0 if value is None else float(value)
    return float(np.percentile(finite, percentile))


def parse_hemisphere(label: str) -> str:
    text = f" {label.strip()} "
    for pattern in LEFT_PATTERNS:
        if pattern.search(text):
            return "left"
    for pattern in RIGHT_PATTERNS:
        if pattern.search(text):
            return "right"
    return "midline_or_unknown"


def canonicalize_region_name(label: str) -> str:
    text = label.strip()
    text = re.sub(r"^ctx-(lh|rh)-", "", text, flags=re.IGNORECASE)
    text = re.sub(r"(?:^|[_\-\s])(left|right|lh|rh|l|r)(?:$|[_\-\s])", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"[_\-]+", " ", text)
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text or label.strip().lower()


def aliases_for_label(label: str) -> List[str]:
    base = label.strip()
    canonical = canonicalize_region_name(base)
    variants = {base, base.lower(), base.replace("_", " "), base.replace("-", " "), canonical, canonical.replace(" ", "_")}
    hemisphere = parse_hemisphere(base)
    if hemisphere in {"left", "right"}:
        variants.add(f"{canonical} {hemisphere}")
        variants.add(f"{canonical}_{hemisphere}")
    return sorted(v for v in variants if v)


def normalize_label(label: str) -> Dict[str, Any]:
    hemisphere = parse_hemisphere(label)
    canonical = canonicalize_region_name(label)
    tokens = canonical.split()
    region_family = " ".join(t for t in tokens if not t.isdigit()).strip() or canonical
    return {
        "original_label": label,
        "canonical_label": canonical,
        "region_family": region_family,
        "hemisphere": hemisphere,
        "aliases": aliases_for_label(label),
    }


def roi_row_key(row: Dict[str, Any]) -> str:
    canonical = str(row.get("canonical_label") or normalize_label(str(row.get("roi_name") or "")).get("canonical_label") or "").strip().lower()
    hemisphere = str(row.get("hemisphere") or normalize_label(str(row.get("roi_name") or "")).get("hemisphere") or "").strip().lower()
    roi_id = row.get("roi_id")
    roi_name = str(row.get("roi_name") or "").strip()
    if roi_id not in (None, ""):
        try:
            roi_id = int(roi_id)
        except (TypeError, ValueError):
            pass
    return f"roi_id={roi_id}|canonical={canonical}|hemisphere={hemisphere}|roi_name={roi_name}"


def serialize_roi_row(row: Dict[str, Any], rank: Optional[int] = None) -> Dict[str, Any]:
    norm = normalize_label(str(row.get("roi_name") or ""))
    aliases = row.get("label_aliases") or norm.get("aliases") or []
    item = {
        "roi_key": roi_row_key(row),
        "roi_id": row.get("roi_id"),
        "roi_name": row.get("roi_name"),
        "canonical_label": str(row.get("canonical_label") or norm.get("canonical_label") or "").strip().lower(),
        "region_family": str(row.get("region_family") or norm.get("region_family") or "").strip().lower(),
        "hemisphere": str(row.get("hemisphere") or norm.get("hemisphere") or "").strip().lower(),
        "label_aliases": list(aliases),
        "mean": _safe_float(row.get("mean")),
        "mean_abs": _safe_float(row.get("mean_abs")),
        "max_abs": _safe_float(row.get("max_abs")),
        "voxel_count": int(row.get("voxel_count") or 0),
        "active_voxel_fraction": _safe_float(row.get("active_voxel_fraction")),
    }
    if rank is not None:
        item["rank"] = int(rank)
    return item


def build_full_roi_rows(roi_rows: Sequence[Dict[str, Any]], sort_key=None) -> List[Dict[str, Any]]:
    rows = list(roi_rows or [])
    if sort_key is not None:
        rows = sorted(rows, key=sort_key)
    return [serialize_roi_row(row, rank=index) for index, row in enumerate(rows, start=1)]


def build_roi_value_vector(roi_rows: Sequence[Dict[str, Any]], sort_key=None) -> List[Dict[str, Any]]:
    vector = []
    for item in build_full_roi_rows(roi_rows, sort_key=sort_key):
        vector.append(
            {
                "rank": item["rank"],
                "roi_key": item["roi_key"],
                "roi_id": item["roi_id"],
                "roi_name": item["roi_name"],
                "canonical_label": item["canonical_label"],
                "region_family": item["region_family"],
                "hemisphere": item["hemisphere"],
                "mean": item["mean"],
                "mean_abs": item["mean_abs"],
                "max_abs": item["max_abs"],
                "voxel_count": item["voxel_count"],
                "active_voxel_fraction": item["active_voxel_fraction"],
            }
        )
    return vector


def stable_full_domain_sort_key(row: Dict[str, Any]) -> Tuple[Any, ...]:
    if row.get("label_id") not in (None, ""):
        return ("label_id", int(row.get("label_id") or 0), int(row.get("roi_id") or 0), str(row.get("roi_name") or ""))
    if row.get("map_index") not in (None, ""):
        return ("map_index", int(row.get("map_index") or 0), int(row.get("roi_id") or 0), str(row.get("roi_name") or ""))
    if row.get("seg_id") not in (None, ""):
        return ("seg_id", int(row.get("seg_id") or 0), int(row.get("roi_id") or 0), str(row.get("roi_name") or ""))
    roi_id = row.get("roi_id")
    try:
        roi_id = int(roi_id)
    except (TypeError, ValueError):
        roi_id = 10**9
    return (
        "roi_id",
        roi_id,
        str(row.get("canonical_label") or normalize_label(str(row.get("roi_name") or "")).get("canonical_label") or ""),
        str(row.get("hemisphere") or normalize_label(str(row.get("roi_name") or "")).get("hemisphere") or ""),
        str(row.get("roi_name") or ""),
    )


def build_stable_full_roi_rows(roi_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return build_full_roi_rows(roi_rows, sort_key=stable_full_domain_sort_key)


def build_stable_roi_value_vector(roi_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return build_roi_value_vector(roi_rows, sort_key=stable_full_domain_sort_key)


def build_full_roi_vector_label_order(roi_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    label_order: List[Dict[str, Any]] = []
    for row in build_stable_full_roi_rows(roi_rows):
        item = {
            "rank": row["rank"],
            "roi_key": row["roi_key"],
            "roi_id": row["roi_id"],
            "roi_name": row["roi_name"],
            "canonical_label": row["canonical_label"],
        }
        for optional_key in ("label_id", "map_index", "seg_id"):
            if optional_key in row or (optional_key in (roi_rows[0] if roi_rows else {})):
                source_value = next((candidate.get(optional_key) for candidate in roi_rows if roi_row_key(candidate) == row["roi_key"]), None)
                item[optional_key] = source_value
        label_order.append(item)
    return label_order


def compute_roi_stats(
    input_path: str,
    atlas_image_path: str,
    atlas_labels_path: str,
    threshold_policy: str = "auto",
    threshold_value: Optional[float] = None,
    min_cluster_size: int = 0,
) -> Dict[str, Any]:
    img, data = load_nifti_3d(input_path)
    atlas_img = nib.load(atlas_image_path)
    atlas_resampled = resample_to_img(source_img=atlas_img, target_img=img, interpolation="nearest", force_resample=True, copy_header=True)
    atlas_data = np.asarray(atlas_resampled.get_fdata(dtype=np.float32)).astype(np.int32)
    label_map = read_atlas_labels(atlas_labels_path)
    threshold = compute_threshold_value(data, threshold_policy, threshold_value)
    roi_rows: List[Dict[str, Any]] = []
    active_mask = np.abs(data) >= threshold if threshold > 0 else np.isfinite(data)
    roi_ids = [int(x) for x in np.unique(atlas_data) if int(x) > 0]
    for roi_id in sorted(roi_ids):
        mask = atlas_data == roi_id
        voxel_count = int(mask.sum())
        if voxel_count <= 0 or (min_cluster_size and voxel_count < int(min_cluster_size)):
            continue
        vals = data[mask]
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            continue
        label = label_map.get(roi_id, f"ROI_{roi_id}")
        norm = normalize_label(label)
        roi_rows.append(
            {
                "roi_id": roi_id,
                "roi_name": label,
                "canonical_label": norm["canonical_label"],
                "region_family": norm["region_family"],
                "hemisphere": norm["hemisphere"],
                "label_aliases": norm["aliases"],
                "mean": _safe_float(np.mean(vals)),
                "mean_abs": _safe_float(np.mean(np.abs(vals))),
                "max_abs": _safe_float(np.max(np.abs(vals))),
                "voxel_count": voxel_count,
                "active_voxel_fraction": _safe_float(np.mean(active_mask[mask])),
            }
        )
    roi_rows.sort(key=lambda item: (-(item["mean_abs"] or 0.0), -(item["active_voxel_fraction"] or 0.0), item["roi_id"]))
    return {
        "input_image": img,
        "input_shape": list(data.shape),
        "input_dtype": str(img.get_data_dtype()),
        "atlas_resampled_shape": list(atlas_resampled.shape),
        "threshold_value": _safe_float(threshold),
        "roi_rows": roi_rows,
    }


def select_top_roi_rows(roi_rows: Sequence[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
    return [dict(row) for row in list(roi_rows)[: max(0, int(top_k))]]


def parse_target_region_query(query_text: str) -> Optional[str]:
    query = (query_text or "").strip()
    if not query:
        return None
    patterns = [
        r"bilateral\s+([A-Za-z0-9_\-\s]+?)(?:[\.\,\;]|$)",
        r"within\s+([A-Za-z0-9_\-\s]+?)(?:[\.\,\;]|$)",
        r"of\s+the\s+([A-Za-z0-9_\-\s]+?)(?:[\.\,\;]|$)",
    ]
    for pattern in patterns:
        match = re.search(pattern, query, flags=re.IGNORECASE)
        if match:
            return canonicalize_region_name(match.group(1))
    return None


def lateralization_index(left_value: float, right_value: float) -> Optional[float]:
    denom = float(left_value) + float(right_value)
    if abs(denom) < 1e-8:
        return None
    return (float(left_value) - float(right_value)) / denom


def classify_lateralization(li: Optional[float], left_value: Optional[float], right_value: Optional[float], threshold: float = 0.2) -> str:
    if li is None or left_value is None or right_value is None:
        return "indeterminate"
    if left_value <= 0 and right_value <= 0:
        return "indeterminate"
    if li >= threshold:
        return "left_lateralized"
    if li <= -threshold:
        return "right_lateralized"
    return "bilateral"


def find_bilateral_pairs(roi_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    grouped: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for row in roi_rows:
        hemisphere = row.get("hemisphere") or parse_hemisphere(row.get("roi_name", ""))
        if hemisphere not in {"left", "right"}:
            continue
        family = row.get("region_family") or canonicalize_region_name(row.get("roi_name", ""))
        grouped.setdefault(family, {})[hemisphere] = row
    pairs: List[Dict[str, Any]] = []
    for family, hemi_rows in grouped.items():
        if "left" not in hemi_rows or "right" not in hemi_rows:
            continue
        left_row = hemi_rows["left"]
        right_row = hemi_rows["right"]
        left_value = float(left_row.get("mean_abs") or 0.0)
        right_value = float(right_row.get("mean_abs") or 0.0)
        li = lateralization_index(left_value, right_value)
        pairs.append(
            {
                "family": family,
                "left_row": left_row,
                "right_row": right_row,
                "left_value": _safe_float(left_value),
                "right_value": _safe_float(right_value),
                "lateralization_index": _safe_float(li),
                "classification": classify_lateralization(li, left_value, right_value),
                "pair_score": _safe_float(left_value + right_value),
            }
        )
    pairs.sort(key=lambda item: (-(item["pair_score"] or 0.0), item["family"]))
    return pairs


def pick_bilateral_pair(roi_rows: Sequence[Dict[str, Any]], target_region_query: Optional[str] = None, top_n: Optional[int] = None) -> Optional[Dict[str, Any]]:
    base_rows = list(roi_rows[:top_n]) if top_n else list(roi_rows)
    pairs = find_bilateral_pairs(base_rows)
    if not pairs and top_n:
        pairs = find_bilateral_pairs(roi_rows)
    if not pairs:
        return None
    query = canonicalize_region_name(target_region_query) if target_region_query else None
    if query:
        for pair in pairs:
            if query in pair["family"] or pair["family"] in query:
                return pair
    return pairs[0]


def pair_descriptor(pair: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if not pair:
        return None
    return {
        "family": pair["family"],
        "left": pair["left_row"].get("canonical_label"),
        "right": pair["right_row"].get("canonical_label"),
        "left_roi_name": pair["left_row"].get("roi_name"),
        "right_roi_name": pair["right_row"].get("roi_name"),
    }


def result_status(status: str, warnings: Optional[Sequence[str]] = None) -> str:
    if status not in {"success", "warning", "failed", "unsupported"}:
        raise ValueError(f"invalid status: {status}")
    if status == "success" and warnings:
        return "warning"
    return status


def base_result(*, case_id: str, task_family: str, method: str, input_path: str, input_sha256_value: str, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    obj = {
        "case_id": case_id,
        "task_family": task_family,
        "method": method,
        "status": "success",
        "analysis_contract_version": "v2",
        "input_path": input_path,
        "input_sha256": input_sha256_value,
        "task_result": {},
        "qa": {},
        "warnings": [],
        "trace_log": [],
        "runtime": {},
    }
    if extra:
        obj.update(extra)
    return obj


def compute_format_validity(prediction: Dict[str, Any], required_fields: Sequence[str]) -> float:
    if not required_fields:
        return 1.0
    task_result = prediction.get("task_result", {}) or {}
    hits = sum(1 for field in required_fields if task_result.get(field) not in (None, "", [], {}))
    return round(hits / len(required_fields), 6)


def median_or_none(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return float(statistics.median(values))


def stats_summary(values: Sequence[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "n": len(values),
        "mean": round(sum(values) / len(values), 6),
        "median": round(float(statistics.median(values)), 6),
        "min": round(min(values), 6),
        "max": round(max(values), 6),
    }


def now_ts() -> float:
    return time.time()
