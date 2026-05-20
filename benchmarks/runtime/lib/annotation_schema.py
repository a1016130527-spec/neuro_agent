#!/usr/bin/env python3
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

from runtime_common import normalize_label

BENCHMARKS_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BENCHMARKS_DIR.parent
DEFAULT_SEMANTIC_MAP = REPO_ROOT / "benchmarks" / "metadata" / "atlas_semantic_label_map.csv"


def _safe_float(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def load_semantic_label_map(path: str | Path | None = None) -> Dict[str, Dict[str, Any]]:
    map_path = Path(path) if path else DEFAULT_SEMANTIC_MAP
    if not map_path.exists():
        return {}
    with map_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        canonical = normalize_label(row.get("canonical_label") or row.get("raw_label") or "").get("canonical_label")
        if canonical:
            out.setdefault(canonical, row)
        for alias in str(row.get("aliases") or "").split(";"):
            alias_key = normalize_label(alias).get("canonical_label")
            if alias_key:
                out.setdefault(alias_key, row)
    return out


def semantic_meta_for_label(label: str, semantic_map: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
    semantic_map = semantic_map or load_semantic_label_map()
    canonical = normalize_label(label or "").get("canonical_label") or ""
    if canonical in semantic_map:
        return semantic_map[canonical]
    for key, row in semantic_map.items():
        if canonical and (key.startswith(canonical + " ") or canonical.startswith(key + " ")):
            return row
    return {}


def sort_annotation_roi_rows(roi_rows: List[Dict[str, Any]], sort_basis: str = "mean_abs") -> List[Dict[str, Any]]:
    basis = (sort_basis or "mean_abs").strip().lower()
    rows = list(roi_rows or [])

    def numeric(row: Dict[str, Any], key: str) -> float:
        value = _safe_float(row.get(key))
        return value if value is not None else 0.0

    if basis in {"ranked", "native", "as_is"}:
        return rows
    if basis == "mean":
        return sorted(rows, key=lambda row: (-(numeric(row, "mean")), int(row.get("roi_id") or row.get("label_id") or 10**9)))
    if basis == "signed_abs":
        return sorted(rows, key=lambda row: (-abs(numeric(row, "mean")), int(row.get("roi_id") or row.get("label_id") or 10**9)))
    if basis == "max_abs":
        return sorted(rows, key=lambda row: (-(numeric(row, "max_abs")), int(row.get("roi_id") or row.get("label_id") or 10**9)))
    if basis in {"label_id", "roi_id"}:
        return sorted(rows, key=lambda row: int(row.get("label_id") or row.get("roi_id") or 10**9))
    return sorted(rows, key=lambda row: (-(numeric(row, "mean_abs")), -(numeric(row, "max_abs")), int(row.get("roi_id") or row.get("label_id") or 10**9)))


def _canonical_label(row: Dict[str, Any], label_canonicalization: str) -> str:
    raw_label = row.get("roi_name") or row.get("canonical_label") or ""
    normalized = normalize_label(raw_label).get("canonical_label") or raw_label
    if (label_canonicalization or "canonical").strip().lower() in {"raw", "none", "off"}:
        return str(raw_label)
    return str(row.get("canonical_label") or normalized)


def enrich_annotation_record(
    record: Dict[str, Any],
    *,
    roi_row: Optional[Dict[str, Any]] = None,
    agent_annotation: Optional[Dict[str, Any]] = None,
    explanation_mode: str,
    threshold_policy: str,
    top_k_sort_basis: str,
    label_canonicalization: str,
    semantic_map: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    row = roi_row or {}
    agent = agent_annotation or {}
    label = record.get("normalized_label") or record.get("canonical_label") or record.get("roi_name") or row.get("roi_name") or ""
    canonical = _canonical_label({**row, "roi_name": label, "canonical_label": record.get("canonical_label") or row.get("canonical_label")}, label_canonicalization)
    meta = semantic_meta_for_label(canonical, semantic_map)
    out = dict(record)
    out.setdefault("canonical_label", canonical)
    out["normalized_label"] = canonical
    out.setdefault("canonical_region", meta.get("canonical_region") or "")
    out.setdefault("canonical_network", meta.get("canonical_network") or "")
    out.setdefault("parent_region", meta.get("parent_region") or "")
    out.setdefault("bilateral_pair_id", meta.get("bilateral_pair_id") or "")
    out.setdefault("evidence_value", row.get("mean_abs") if row.get("mean_abs") is not None else record.get("mean_abs"))
    out.setdefault("evidence_rank", record.get("rank"))
    out.setdefault("source_roi_key", row.get("roi_key") or row.get("roi_id") or row.get("label_id") or record.get("roi_id"))
    out.setdefault("top_k_sort_basis", top_k_sort_basis)
    out.setdefault("threshold_policy", threshold_policy)
    out.setdefault("label_canonicalization", label_canonicalization)
    out.setdefault("explanation_mode", explanation_mode)

    if explanation_mode == "agent_generated":
        out.setdefault("functional_description", agent.get("functional_description") or agent.get("description") or record.get("description") or "")
        out.setdefault("network_interpretation", agent.get("network_interpretation") or "")
        out.setdefault(
            "spatial_evidence_summary",
            agent.get("spatial_evidence_summary")
            or f"Selected from atlas ROI evidence with rank {out.get('evidence_rank')} using {top_k_sort_basis}.",
        )
        out.setdefault("uncertainty_or_limitation", agent.get("uncertainty_or_limitation") or "This interpretation is atlas-dependent.")
    else:
        out.setdefault("functional_description", "")
        out.setdefault("network_interpretation", "")
        out.setdefault("spatial_evidence_summary", f"ROI ranked by atlas-level evidence using {top_k_sort_basis}.")
        out.setdefault("uncertainty_or_limitation", "Label-only mature-tool baseline; no free-form semantic explanation generated.")
    return out
