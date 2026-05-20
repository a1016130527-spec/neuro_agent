#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _ensure_project_python() -> None:
    root = Path(__file__).resolve().parents[2]
    venv_root = root / ".venv"
    venv_python = venv_root / "bin" / "python"
    current_prefix = Path(getattr(sys, "prefix", "")).resolve()
    if venv_python.exists() and current_prefix != venv_root.resolve():
        os.execv(str(venv_python), [str(venv_python), __file__, *sys.argv[1:]])


_ensure_project_python()

SCRIPT_DIR = Path(__file__).resolve().parent
BENCHMARKS_DIR = SCRIPT_DIR.parent
REPO_ROOT = BENCHMARKS_DIR.parent
RUNTIME_DIR = BENCHMARKS_DIR / "runtime"
LIB_DIR = RUNTIME_DIR / "lib"
for candidate in (str(LIB_DIR), str(RUNTIME_DIR), str(SCRIPT_DIR), str(REPO_ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from runtime_common import compute_format_validity, normalize_label, now_ts, read_json, write_json

ROUND_DIGITS = 6

STATUS_OK = "ok"
STATUS_PARTIAL = "partial"
STATUS_INVALID_PREDICTION_SCHEMA = "invalid_prediction_schema"
STATUS_INVALID_GOLD_SCHEMA = "invalid_gold_schema"
STATUS_TASK_FAMILY_MISMATCH = "task_family_mismatch"
STATUS_UNSUPPORTED_TASK_FAMILY = "unsupported_task_family"
STATUS_MISSING_REFERENCE_DATA = "missing_reference_data"
STATUS_CONTAMINATED_PREDICTION = "contaminated_prediction_payload"

ATLAS_SCORE_EXACT_MATCH = 1.0
ATLAS_SCORE_RESOLVED_ONLY = 0.6
ATLAS_SCORE_MISMATCH = 0.0

SUPPORTED_TASKS = {"roi_quant", "annotation", "lateralization", "network_report", "recovery"}

TASK_POLICIES: Dict[str, Dict[str, Any]] = {
    "roi_quant": {
        "required_prediction_fields": ["atlas", "roi_rows", "full_roi_rows", "summary", "top_k", "requested_atlas", "resolved_atlas", "roi_agent_metadata"],
        "required_prediction_core": ["roi_rows", "full_roi_rows"],
        "required_gold_core": ["roi_universe", "roi_values", "accepted_regions_candidate", "ranked_regions_candidate", "value_definition", "review_status"],
        "required_reference_fields": [],
        "priority_default_top_k": 3,
    },
    "annotation": {
        "required_prediction_fields": [
            "roi_rows",
            "annotations",
            "normalized_label",
            "top_label_aliases",
            "requested_atlas",
            "resolved_atlas",
        ],
        "required_prediction_core": ["annotations"],
        "required_gold_core": ["accepted_label_aliases", "consensus_roi_regions", "accepted_hemisphere_parse", "reference_evidence"],
        "required_reference_fields": ["reference_a_top", "reference_b_top", "reference_a_path", "reference_b_path"],
    },
    "lateralization": {
        "required_prediction_fields": [
            "matched_pair",
            "left_value",
            "right_value",
            "classification",
            "requested_atlas",
            "resolved_atlas",
        ],
        "required_prediction_core": ["classification", "matched_pair"],
        "required_gold_core": [
            "accepted_hemisphere_parse",
            "accepted_bilateral_pairs",
            "accepted_classifications",
            "li_tolerance",
            "reference_evidence",
        ],
        "required_reference_fields": [
            "reference_a_path",
            "reference_b_path",
            "reference_a_li",
            "reference_b_li",
            "reference_a_classification",
            "reference_b_classification",
        ],
    },
    "network_report": {
        "required_prediction_fields": ["report_sections", "graph_metrics", "provenance"],
        "required_prediction_core": ["report_sections", "graph_metrics"],
        "required_gold_core": ["expected_report_sections", "expected_graph_metrics", "required_provenance_fields"],
        "required_reference_fields": [],
        "layer_weights": {"semantic_score": 1 / 3, "structure_score": 1 / 3, "compliance_score": 1 / 3},
        "semantic_weights": {"section_coverage_score": 0.5, "metric_coverage_score": 0.5},
        "structure_weights": {"provenance_coverage_score": 1.0},
        "compliance_weights": {"format_validity_score": 1.0},
    },
    "recovery": {
        "required_prediction_fields": ["status", "warning_expected", "behavior", "provenance"],
        "required_prediction_core": ["status", "behavior"],
        "required_gold_core": ["expected_behavior", "expected_warning", "expected_status", "required_provenance_fields"],
        "required_reference_fields": [],
        "allowed_behaviors": ["should_warn_or_fail_cleanly", "should_repair_then_complete"],
        "allowed_statuses": ["success", "warning"],
        "layer_weights": {"semantic_score": 1 / 3, "structure_score": 1 / 3, "compliance_score": 1 / 3},
        "semantic_weights": {"behavior_match_score": 0.5, "warning_match_score": 0.5},
        "structure_weights": {"status_match_score": 0.5, "provenance_coverage_score": 0.5},
        "compliance_weights": {"format_validity_score": 1.0},
    },
}


def _round(value: float) -> float:
    return round(float(value), ROUND_DIGITS)


def _is_present(value: Any) -> bool:
    return value not in (None, "", [], {})


def _is_bool(value: Any) -> bool:
    return isinstance(value, bool)


def _safe_number(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if out != out or out in (float("inf"), float("-inf")):
        return None
    return out


def _lower_text(value: Any) -> str:
    return str(value or "").strip().lower()


def _canonical_label(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    return str(normalize_label(text).get("canonical_label") or "").strip().lower()


def _canonical_hemisphere(value: Any) -> str:
    text = str(value or "").strip().lower()
    if text in {"left", "right", "midline_or_unknown"}:
        return text
    return _lower_text(normalize_label(str(value or "")).get("hemisphere"))


def _roi_key(row: Dict[str, Any]) -> str:
    roi_id = row.get("roi_id")
    if roi_id not in (None, ""):
        try:
            roi_id = int(roi_id)
        except (TypeError, ValueError):
            roi_id = row.get("roi_id")
    canonical = _canonical_label(row.get("canonical_label") or row.get("roi_name"))
    hemisphere = _canonical_hemisphere(row.get("hemisphere") or row.get("roi_name"))
    roi_name = str(row.get("roi_name") or "").strip()
    return f"roi_id={roi_id}|canonical={canonical}|hemisphere={hemisphere}|roi_name={roi_name}"


def _safe_int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _ordered_unique(values: Sequence[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for value in values:
        if not value or value in seen:
            continue
        out.append(value)
        seen.add(value)
    return out


def _present_missing_fields(task_result: Dict[str, Any], fields: Sequence[str]) -> Tuple[List[str], List[str]]:
    present = [field for field in fields if _is_present(task_result.get(field))]
    missing = [field for field in fields if field not in present]
    return present, missing


def _normalize_full_roi_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for fallback_rank, row in enumerate(rows or [], start=1):
        item = dict(row or {})
        item["rank"] = _safe_int(item.get("rank")) or fallback_rank
        item["roi_key"] = str(item.get("roi_key") or _roi_key(item))
        item["roi_id"] = _safe_int(item.get("roi_id"))
        item["roi_name"] = str(item.get("roi_name") or "").strip()
        item["canonical_label"] = _canonical_label(item.get("canonical_label") or item.get("roi_name"))
        item["region_family"] = _canonical_label(item.get("region_family") or "")
        item["hemisphere"] = _canonical_hemisphere(item.get("hemisphere") or item.get("roi_name"))
        item["mean"] = _safe_number(item.get("mean")) if _safe_number(item.get("mean")) is not None else _safe_number(item.get("mean_consensus"))
        item["mean_abs"] = _safe_number(item.get("mean_abs")) if _safe_number(item.get("mean_abs")) is not None else _safe_number(item.get("mean_abs_consensus"))
        item["max_abs"] = _safe_number(item.get("max_abs"))
        item["voxel_count"] = _safe_int(item.get("voxel_count")) if _safe_int(item.get("voxel_count")) is not None else _safe_int(item.get("voxel_count_consensus"))
        item["active_voxel_fraction"] = _safe_number(item.get("active_voxel_fraction")) if _safe_number(item.get("active_voxel_fraction")) is not None else _safe_number(item.get("active_voxel_fraction_consensus"))
        out.append(item)
    out.sort(key=lambda row: (row.get("rank") or 0, row.get("roi_key") or ""))
    return out


def _prediction_full_roi_rows(pred: Dict[str, Any]) -> List[Dict[str, Any]]:
    task_result = pred.get("task_result", {}) or {}
    rows = task_result.get("full_roi_rows") or task_result.get("full_roi_vector") or []
    return _normalize_full_roi_rows(rows)


def _gold_full_roi_rows(gold: Dict[str, Any]) -> List[Dict[str, Any]]:
    gold_result = gold.get("gold_result", {}) or {}
    reference = gold_result.get("reference_evidence", {}) or {}
    rows = reference.get("consensus_full_roi_vector") or gold_result.get("full_roi_vector") or gold_result.get("accepted_roi_vector") or []
    return _normalize_full_roi_rows(rows)


def _prediction_ranked_roi_rows(pred: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str]:
    task_result = pred.get("task_result", {}) or {}
    if task_result.get("roi_rows"):
        return _normalize_full_roi_rows(task_result.get("roi_rows") or []), "roi_rows"
    if task_result.get("full_roi_rows"):
        return _normalize_full_roi_rows(task_result.get("full_roi_rows") or []), "full_roi_rows_fallback"
    if task_result.get("full_roi_vector"):
        return _normalize_full_roi_rows(task_result.get("full_roi_vector") or []), "full_roi_vector_fallback"
    return [], "missing"


def _gold_ranked_roi_rows(gold: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str]:
    gold_result = gold.get("gold_result", {}) or {}
    reference = gold_result.get("reference_evidence", {}) or {}
    if gold_result.get("accepted_roi_vector"):
        return _normalize_full_roi_rows(gold_result.get("accepted_roi_vector") or []), "accepted_roi_vector"
    if reference.get("reference_a_top") or reference.get("reference_b_top"):
        ranked_names = _ordered_unique(
            [_canonical_label(item) for item in (reference.get("reference_a_top") or [])]
            + [_canonical_label(item) for item in (reference.get("reference_b_top") or [])]
        )
        return (
            [
                {
                    "rank": idx,
                    "roi_key": f"roi_id=None|canonical={name}|hemisphere=midline_or_unknown|roi_name={name}",
                    "roi_id": None,
                    "roi_name": name,
                    "canonical_label": name,
                    "region_family": name,
                    "hemisphere": "midline_or_unknown",
                }
                for idx, name in enumerate(ranked_names, start=1)
            ],
            "reference_top_lists_fallback",
        )
    if gold_result.get("full_roi_vector"):
        return _normalize_full_roi_rows(gold_result.get("full_roi_vector") or []), "full_roi_vector_fallback"
    return [], "missing"


def _top_exact_roi_keys(rows: Sequence[Dict[str, Any]], limit: int) -> List[str]:
    return [row.get("roi_key") for row in list(rows or [])[: max(0, int(limit))] if row.get("roi_key")]


def _row_map_by_key(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(row.get("roi_key")): row for row in rows or [] if row.get("roi_key")}


def _normalize_distribution(rows: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    values: Dict[str, float] = {}
    total = 0.0
    for row in rows or []:
        key = row.get("roi_key")
        value = _safe_number(row.get("mean_abs"))
        if not key or value is None or value <= 0:
            continue
        values[str(key)] = float(value)
        total += float(value)
    if total <= 0:
        return {}
    return {key: value / total for key, value in values.items()}


def _spearman_from_maps(a_map: Dict[str, float], b_map: Dict[str, float], keys: Sequence[str]) -> float:
    ordered = [key for key in keys if key in a_map or key in b_map]
    if len(ordered) < 2:
        return 0.0
    a_vals = [float(a_map.get(key, 0.0)) for key in ordered]
    b_vals = [float(b_map.get(key, 0.0)) for key in ordered]
    if max(a_vals) == min(a_vals) or max(b_vals) == min(b_vals):
        return 0.0

    def _ranks(values: Sequence[float]) -> List[float]:
        indexed = sorted(enumerate(values), key=lambda item: item[1])
        out = [0.0] * len(values)
        idx = 0
        while idx < len(indexed):
            end = idx + 1
            while end < len(indexed) and indexed[end][1] == indexed[idx][1]:
                end += 1
            rank = (idx + end - 1) / 2.0 + 1.0
            for pos in range(idx, end):
                out[indexed[pos][0]] = rank
            idx = end
        return out

    def _pearson(x: Sequence[float], y: Sequence[float]) -> float:
        n = len(x)
        if n < 2:
            return 0.0
        mean_x = sum(x) / n
        mean_y = sum(y) / n
        num = sum((xv - mean_x) * (yv - mean_y) for xv, yv in zip(x, y))
        den_x = sum((xv - mean_x) ** 2 for xv in x)
        den_y = sum((yv - mean_y) ** 2 for yv in y)
        if den_x <= 0 or den_y <= 0:
            return 0.0
        return num / ((den_x ** 0.5) * (den_y ** 0.5))

    return _pearson(_ranks(a_vals), _ranks(b_vals))


def _f1_score(match_count: int, predicted_count: int, gold_count: int) -> float:
    if predicted_count <= 0 or gold_count <= 0 or match_count <= 0:
        return 0.0
    precision = match_count / predicted_count
    recall = match_count / gold_count
    if precision + recall == 0:
        return 0.0
    return (2.0 * precision * recall) / (precision + recall)


def _weighted_average(component_scores: Dict[str, float], weights: Dict[str, float]) -> Tuple[float, Dict[str, Dict[str, float]]]:
    total = 0.0
    breakdown: Dict[str, Dict[str, float]] = {}
    for key, weight in weights.items():
        score = float(component_scores.get(key, 0.0))
        contribution = score * float(weight)
        total += contribution
        breakdown[key] = {"score": _round(score), "weight": _round(weight), "contribution": _round(contribution)}
    return total, breakdown


def _layered_primary_score(component_scores: Dict[str, float], policy: Dict[str, Any]) -> Tuple[float, Dict[str, Dict[str, float]]]:
    return _weighted_average(component_scores, policy["layer_weights"])


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def _safe_mean(values: Sequence[Optional[float]]) -> float:
    valid = [float(value) for value in values if value is not None]
    if not valid:
        return 0.0
    return sum(valid) / len(valid)


def _pearson_corr(x: Sequence[float], y: Sequence[float]) -> float:
    n = len(x)
    if n < 2:
        return 0.0
    mean_x = sum(x) / n
    mean_y = sum(y) / n
    num = sum((xv - mean_x) * (yv - mean_y) for xv, yv in zip(x, y))
    den_x = sum((xv - mean_x) ** 2 for xv in x)
    den_y = sum((yv - mean_y) ** 2 for yv in y)
    if den_x <= 0 or den_y <= 0:
        return 0.0
    return num / math.sqrt(den_x * den_y)


def _spearman_corr(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        return 0.0

    def _ranks(values: Sequence[float]) -> List[float]:
        indexed = sorted(enumerate(values), key=lambda item: item[1])
        out = [0.0] * len(values)
        idx = 0
        while idx < len(indexed):
            end = idx + 1
            while end < len(indexed) and indexed[end][1] == indexed[idx][1]:
                end += 1
            rank = (idx + end - 1) / 2.0 + 1.0
            for pos in range(idx, end):
                out[indexed[pos][0]] = rank
            idx = end
        return out

    return _pearson_corr(_ranks(x), _ranks(y))


def _icc_a1(x: Sequence[float], y: Sequence[float]) -> float:
    if len(x) != len(y) or len(x) < 2:
        return 0.0
    rows = [[float(a), float(b)] for a, b in zip(x, y)]
    n = len(rows)
    k = 2
    grand = sum(sum(row) for row in rows) / (n * k)
    row_means = [sum(row) / k for row in rows]
    col_means = [sum(row[col] for row in rows) / n for col in range(k)]
    ss_rows = k * sum((row_mean - grand) ** 2 for row_mean in row_means)
    ss_cols = n * sum((col_mean - grand) ** 2 for col_mean in col_means)
    ss_total = sum((value - grand) ** 2 for row in rows for value in row)
    ss_error = ss_total - ss_rows - ss_cols
    if n <= 1:
        return 0.0
    ms_rows = ss_rows / (n - 1)
    ms_cols = ss_cols / (k - 1)
    ms_error = ss_error / ((n - 1) * (k - 1))
    denom = ms_rows + (k - 1) * ms_error + (k * (ms_cols - ms_error) / n)
    if denom == 0:
        return 0.0
    return (ms_rows - ms_error) / denom


def _metric_normalizer(metric_name: str, value: Optional[float]) -> float:
    if value is None:
        return 0.0
    val = float(value)
    if not math.isfinite(val):
        return 0.0
    if metric_name in {"icc", "pearson_r", "spearman_rho", "ccc", "kappa"}:
        return _clamp01((val + 1.0) / 2.0)
    if metric_name in {"nmae", "nrmse", "li_mae", "li_rmse"}:
        return _clamp01(1.0 - val)
    return _clamp01(val)


def _roi_primary_component_scores(
    *,
    icc: Optional[float],
    pearson_r: Optional[float],
    spearman_rho: Optional[float],
    nmae: Optional[float],
    nrmse: Optional[float],
) -> Dict[str, float]:
    return {
        "score_icc": 0.0 if icc is None else float(icc),
        "score_pearson": 0.0 if pearson_r is None else float(pearson_r),
        "score_spearman": 0.0 if spearman_rho is None else float(spearman_rho),
        "score_nmae": _clamp01(1.0 - float(nmae)) if nmae is not None else 0.0,
        "score_nrmse": _clamp01(1.0 - float(nrmse)) if nrmse is not None else 0.0,
    }


def _top_annotation_labels(pred: Dict[str, Any]) -> List[str]:
    annotations = (pred.get("task_result", {}) or {}).get("annotations", []) or []
    if not annotations:
        annotations = (pred.get("task_result", {}) or {}).get("top_annotations", []) or []
    ranked = sorted(
        [dict(item or {}) for item in annotations],
        key=lambda item: (_safe_int(item.get("rank")) or 10**9, str(item.get("normalized_label") or item.get("roi_name") or "")),
    )
    labels = []
    for item in ranked:
        label = _canonical_label(item.get("normalized_label") or item.get("roi_name"))
        if label:
            labels.append(label)
    return _ordered_unique(labels)


def _annotation_relevance_map(gold: Dict[str, Any]) -> Dict[str, float]:
    gold_result = gold.get("gold_result", {}) or {}
    raw = gold_result.get("ranked_relevance") or {}
    out: Dict[str, float] = {}
    if isinstance(raw, dict):
        for label, value in raw.items():
            canonical = _canonical_label(label)
            score = _safe_number(value)
            if canonical and score is not None:
                out[canonical] = max(out.get(canonical, 0.0), float(score))
    records = [dict(item or {}) for item in (gold_result.get("accepted_annotation_records") or [])]
    for item in records:
        canonical = _canonical_label(item.get("canonical_label") or item.get("roi_name"))
        if canonical:
            out[canonical] = max(out.get(canonical, 0.0), 3.0)
        family = _label_family(canonical)
        if family:
            out[family] = max(out.get(family, 0.0), 1.0)
    for label in _gold_annotation_labels(gold):
        if label:
            out[label] = max(out.get(label, 0.0), 3.0)
            family = _label_family(label)
            if family:
                out[family] = max(out.get(family, 0.0), 1.0)
    return out


def _annotation_label_relevance(label: str, relevance: Dict[str, float]) -> float:
    canonical = _canonical_label(label)
    if canonical in relevance:
        return float(relevance[canonical])
    family = _label_family(canonical)
    return float(relevance.get(family, 0.0))


def _dcg(relevances: Sequence[float]) -> float:
    total = 0.0
    for idx, rel in enumerate(relevances, start=1):
        total += ((2.0 ** float(rel)) - 1.0) / math.log2(idx + 1.0)
    return total


def _ndcg_at_k(pred_labels: Sequence[str], relevance: Dict[str, float], k: int) -> float:
    if k <= 0:
        return 0.0
    gains = [_annotation_label_relevance(label, relevance) for label in list(pred_labels)[:k]]
    ideal = sorted([value for value in relevance.values() if value > 0], reverse=True)[:k]
    denom = _dcg(ideal)
    return 0.0 if denom <= 0 else _clamp01(_dcg(gains) / denom)


def _mrr_at_k(pred_labels: Sequence[str], gold_labels: Sequence[str], k: int) -> float:
    gold_set = set(gold_labels)
    if not gold_set:
        return 0.0
    for idx, label in enumerate(list(pred_labels)[:k], start=1):
        if label in gold_set:
            return 1.0 / idx
    return 0.0


def _gold_annotation_labels(gold: Dict[str, Any]) -> List[str]:
    gold_result = gold.get("gold_result", {}) or {}
    records = [dict(item or {}) for item in (gold_result.get("accepted_annotation_records") or [])]
    if records:
        records.sort(key=lambda item: (_safe_int(item.get("source_rank")) or 10**9, str(item.get("canonical_label") or item.get("roi_name") or "")))
        labels = [_canonical_label(item.get("canonical_label") or item.get("roi_name")) for item in records]
        return _ordered_unique(labels)
    labels = [_canonical_label(item) for item in (gold_result.get("accepted_label_aliases") or [])]
    return _ordered_unique(labels)


def _label_family(label: str) -> str:
    return _canonical_label(normalize_label(label).get("region_family"))


def _macro_f1_multiclass(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> float:
    if not y_true or not y_pred or len(y_true) != len(y_pred):
        return 0.0
    scores: List[float] = []
    for label in labels:
        tp = sum(1 for truth, pred in zip(y_true, y_pred) if truth == label and pred == label)
        fp = sum(1 for truth, pred in zip(y_true, y_pred) if truth != label and pred == label)
        fn = sum(1 for truth, pred in zip(y_true, y_pred) if truth == label and pred != label)
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        scores.append(0.0 if precision + recall == 0 else (2.0 * precision * recall) / (precision + recall))
    return _safe_mean(scores)


def _classification_metrics_single(pred_label: str, gold_label: str, labels: Sequence[str]) -> Tuple[float, float]:
    label_space = list(labels)
    if gold_label and gold_label not in label_space:
        label_space.append(gold_label)
    if pred_label and pred_label not in label_space:
        label_space.append(pred_label)
    if not label_space or not gold_label:
        return 0.0, 0.0

    macro_terms: List[float] = []
    recalls: List[float] = []
    for label in label_space:
        tp = 1 if pred_label == label and gold_label == label else 0
        fp = 1 if pred_label == label and gold_label != label else 0
        fn = 1 if pred_label != label and gold_label == label else 0
        tn = 1 if pred_label != label and gold_label != label else 0
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        specificity = tn / (tn + fp) if tn + fp > 0 else 0.0
        macro_terms.append(0.0 if precision + recall == 0 else (2.0 * precision * recall) / (precision + recall))
        if gold_label == label:
            recalls.append((recall + specificity) / 2.0)
    return _safe_mean(macro_terms), _safe_mean(recalls)


def _ccc(values_a: Sequence[float], values_b: Sequence[float]) -> float:
    n = len(values_a)
    if n < 2 or len(values_b) != n:
        return 0.0
    mean_a = sum(values_a) / n
    mean_b = sum(values_b) / n
    var_a = sum((x - mean_a) ** 2 for x in values_a) / n
    var_b = sum((y - mean_b) ** 2 for y in values_b) / n
    cov = sum((x - mean_a) * (y - mean_b) for x, y in zip(values_a, values_b)) / n
    denom = var_a + var_b + (mean_a - mean_b) ** 2
    if denom <= 0:
        return 0.0
    return (2.0 * cov) / denom


def _align_roi_vectors(pred: Dict[str, Any], gold: Dict[str, Any]) -> Tuple[List[str], List[float], List[float]]:
    pred_rows = _prediction_full_roi_rows(pred)
    if not pred_rows:
        ranked_rows, _ = _prediction_ranked_roi_rows(pred)
        pred_rows = ranked_rows
    gold_rows = _gold_full_roi_rows(gold)
    if not gold_rows:
        gold_rows, _ = _gold_ranked_roi_rows(gold)
    pred_map = _row_map_by_key(pred_rows)
    gold_map = _row_map_by_key(gold_rows)
    ordered_keys = _ordered_unique([str(row.get("roi_key")) for row in gold_rows if row.get("roi_key")] + [str(row.get("roi_key")) for row in pred_rows if row.get("roi_key")])
    pred_values: List[float] = []
    gold_values: List[float] = []
    for key in ordered_keys:
        pred_row = pred_map.get(key) or {}
        gold_row = gold_map.get(key) or {}
        pred_values.append(float(_safe_number(pred_row.get("mean_abs")) or 0.0))
        gold_values.append(float(_safe_number(gold_row.get("mean_abs")) or 0.0))
    return ordered_keys, pred_values, gold_values


def _atlas_score(pred: Dict[str, Any], gold: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    pred_task = pred.get("task_result", {}) or {}
    gold_task = gold.get("gold_result", {}) or {}
    pred_requested = pred_task.get("requested_atlas")
    pred_resolved = pred_task.get("resolved_atlas")
    gold_requested = gold_task.get("requested_atlas")
    gold_resolved = gold_task.get("resolved_atlas")
    if pred_requested == gold_requested and pred_resolved == gold_resolved and pred_resolved:
        score = ATLAS_SCORE_EXACT_MATCH
        reason = "requested_and_resolved_match_gold"
    elif pred_resolved and pred_resolved == gold_resolved:
        score = ATLAS_SCORE_RESOLVED_ONLY
        reason = "resolved_matches_gold_requested_differs"
    else:
        score = ATLAS_SCORE_MISMATCH
        reason = "atlas_mismatch"
    return score, {
        "policy_term": "atlas_alignment_score",
        "reason": reason,
        "pred_requested_atlas": pred_requested,
        "pred_resolved_atlas": pred_resolved,
        "gold_requested_atlas": gold_requested,
        "gold_resolved_atlas": gold_resolved,
    }


def build_compliance_score(pred: Dict[str, Any], gold: Dict[str, Any], task_family: str) -> Dict[str, Any]:
    policy = TASK_POLICIES[task_family]
    task_result = pred.get("task_result", {}) or {}
    required_fields = list(policy["required_prediction_fields"])
    present_fields, missing_fields = _present_missing_fields(task_result, required_fields)
    format_validity = compute_format_validity(pred, required_fields)
    penalties: List[Dict[str, Any]] = []
    if task_family in {"network_report", "recovery"}:
        component_scores = {"format_validity_score": format_validity}
        compliance_score, compliance_breakdown = _weighted_average(component_scores, policy["compliance_weights"])
        if missing_fields:
            penalties.append(
                {
                    "type": "format_missing_fields",
                    "fields": missing_fields,
                    "effect_on": "format_validity_score",
                    "policy_term": "compliance",
                }
            )
        return {
            "subscores": {
                "format_validity_score": _round(format_validity),
                "compliance_score": _round(compliance_score),
            },
            "trace": {
                "required_fields": required_fields,
                "present_fields": present_fields,
                "missing_fields": missing_fields,
                "weight_breakdown": compliance_breakdown,
            },
            "applied_penalties": penalties,
            "format_missing_fields": missing_fields,
        }

    atlas_alignment_score, atlas_trace = _atlas_score(pred, gold)
    component_scores = {
        "atlas_alignment_score": atlas_alignment_score,
        "format_validity_score": format_validity,
    }
    compliance_score, compliance_breakdown = _weighted_average(component_scores, policy["compliance_weights"])
    if missing_fields:
        penalties.append(
            {
                "type": "format_missing_fields",
                "fields": missing_fields,
                "effect_on": "format_validity_score",
                "policy_term": "compliance",
            }
        )
    if atlas_alignment_score < 1.0:
        penalties.append(
            {
                "type": "atlas_alignment_penalty",
                "effect_on": "atlas_alignment_score",
                "policy_term": "compliance",
                "details": atlas_trace["reason"],
            }
        )
    return {
        "subscores": {
            "atlas_alignment_score": _round(atlas_alignment_score),
            "format_validity_score": _round(format_validity),
            "compliance_score": _round(compliance_score),
        },
        "trace": {
            "required_fields": required_fields,
            "present_fields": present_fields,
            "missing_fields": missing_fields,
            "atlas_policy": atlas_trace,
            "weight_breakdown": compliance_breakdown,
        },
        "applied_penalties": penalties,
        "format_missing_fields": missing_fields,
    }


def _prediction_regions(pred: Dict[str, Any]) -> List[str]:
    regions: List[str] = []
    for row in pred.get("task_result", {}).get("roi_rows", []) or []:
        canonical = row.get("canonical_label") or _canonical_label(row.get("roi_name", ""))
        if canonical:
            regions.append(canonical)
    return _ordered_unique(regions)


def _canonical_pair_repr(pair: Optional[Dict[str, Any]]) -> Optional[Tuple[str, str, str]]:
    if not pair:
        return None
    family = _canonical_label(pair.get("family") or "")
    left = _canonical_label(pair.get("left_roi_name") or pair.get("left"))
    right = _canonical_label(pair.get("right_roi_name") or pair.get("right"))
    if not any([family, left, right]):
        return None
    return family, left, right


def _roi_agent_sensitive_score(pred: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    metadata = ((pred.get("task_result", {}) or {}).get("roi_agent_metadata") or {})
    atlas_choice = metadata.get("atlas_choice") or {}
    threshold = metadata.get("threshold") or {}
    preprocessing = metadata.get("preprocessing") or {}
    parcellation = metadata.get("parcellation") or {}
    components = {
        "atlas_choice_exposed": 1.0 if _is_present(atlas_choice.get("requested_atlas")) and _is_present(atlas_choice.get("resolved_atlas")) else 0.0,
        "threshold_trace_exposed": 1.0 if _is_present(threshold.get("policy")) and _safe_number(threshold.get("value")) is not None else 0.0,
        "preprocessing_trace_exposed": 1.0 if isinstance(preprocessing.get("performed"), bool) and isinstance(preprocessing.get("stages", []), list) else 0.0,
        "parcellation_trace_exposed": 1.0 if _is_present(parcellation.get("extractor")) and _safe_int(parcellation.get("n_ranked_rois")) is not None else 0.0,
    }
    score = sum(components.values()) / len(components) if components else 0.0
    return score, {"components": {key: _round(value) for key, value in components.items()}, "metadata": metadata}


def _region_id(value: Any) -> str:
    if isinstance(value, dict):
        if value.get("roi_key"):
            return str(value.get("roi_key"))
        return _roi_key(value)
    return str(value or "").strip()


def _region_ids(values: Sequence[Any]) -> List[str]:
    return _ordered_unique([_region_id(value) for value in values or [] if _region_id(value)])


def _structured_gold_payload(gold: Dict[str, Any]) -> Dict[str, Any]:
    gold_result = gold.get("gold_result", {}) or {}
    return gold_result if isinstance(gold_result, dict) else {}


def _structured_gold_values(gold_result: Dict[str, Any]) -> Dict[str, float]:
    values = gold_result.get("roi_values") or {}
    out: Dict[str, float] = {}
    if isinstance(values, dict):
        for key, value in values.items():
            number = _safe_number(value)
            if key and number is not None:
                out[str(key)] = float(number)
    elif isinstance(values, list):
        for item in values:
            if not isinstance(item, dict):
                continue
            key = _region_id(item)
            number = _safe_number(item.get("roi_value") or item.get("value") or item.get("positive_signal_mass_fraction"))
            if key and number is not None:
                out[key] = float(number)
    return out


def _structured_ranked_gold(gold_result: Dict[str, Any], *, use_final: bool) -> List[str]:
    field = "ranked_regions_final" if use_final else "ranked_regions_candidate"
    ranked = _region_ids(gold_result.get(field) or [])
    if ranked:
        return ranked
    values = _structured_gold_values(gold_result)
    return [key for key, _ in sorted(values.items(), key=lambda item: (-item[1], item[0]))]


def _structured_accepted_gold(gold_result: Dict[str, Any]) -> Tuple[List[str], str]:
    final = _region_ids(gold_result.get("accepted_regions_final") or [])
    ranked_final = _region_ids(gold_result.get("ranked_regions_final") or [])
    review_status = str(gold_result.get("review_status") or "candidate_only")
    if final and review_status in {"adjudicated", "partially_reviewed"}:
        return final, "final"
    candidate = _region_ids(gold_result.get("accepted_regions_candidate") or [])
    return candidate, "candidate"


def _prediction_roi_score(row: Dict[str, Any]) -> float:
    for key in ("roi_value", "score", "mean_abs"):
        value = _safe_number(row.get(key))
        if value is not None:
            return max(0.0, float(value))
    mean = _safe_number(row.get("mean"))
    return max(0.0, float(mean)) if mean is not None else 0.0


def _structured_prediction_values(pred: Dict[str, Any]) -> Tuple[Dict[str, float], List[str], List[str], str]:
    rows = _prediction_full_roi_rows(pred)
    source = "full_roi_rows"
    if not rows:
        rows, source = _prediction_ranked_roi_rows(pred)
    raw_values: Dict[str, float] = {}
    for row in rows or []:
        key = str(row.get("roi_key") or _roi_key(row))
        if not key:
            continue
        raw_values[key] = _prediction_roi_score(row)
    total = sum(value for value in raw_values.values() if value > 0)
    values = {key: (value / total if total > 0 and value > 0 else 0.0) for key, value in raw_values.items()}
    ranked = [key for key, value in sorted(values.items(), key=lambda item: (-item[1], item[0])) if value > 0]
    accepted = _candidate_regions_from_values(values)
    return values, accepted, ranked, source


def _candidate_regions_from_values(values: Dict[str, float], threshold: float = 0.05, coverage: float = 0.85) -> List[str]:
    selected: List[str] = []
    cumulative = 0.0
    for key, value in sorted(values.items(), key=lambda item: (-item[1], item[0])):
        if value < threshold:
            continue
        selected.append(key)
        cumulative += value
        if cumulative >= coverage:
            break
    return selected


def _ranking_rank_map(ranked: Sequence[str]) -> Dict[str, int]:
    return {key: idx for idx, key in enumerate(_ordered_unique(list(ranked)), start=1)}


def _spearman_for_rankings(pred_ranked: Sequence[str], gold_ranked: Sequence[str], universe: Sequence[str]) -> float:
    if len(universe) < 2:
        return 0.0
    pred_map = _ranking_rank_map(pred_ranked)
    gold_map = _ranking_rank_map(gold_ranked)
    pred_missing = len(pred_map) + 1
    gold_missing = len(gold_map) + 1
    pred_values = [float(pred_map.get(key, pred_missing)) for key in universe]
    gold_values = [float(gold_map.get(key, gold_missing)) for key in universe]
    return _spearman_corr(pred_values, gold_values)


def _kendall_tau_for_rankings(pred_ranked: Sequence[str], gold_ranked: Sequence[str], universe: Sequence[str]) -> float:
    pred_map = _ranking_rank_map(pred_ranked)
    gold_map = _ranking_rank_map(gold_ranked)
    pred_missing = len(pred_map) + 1
    gold_missing = len(gold_map) + 1
    concordant = 0
    discordant = 0
    keys = list(universe)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            pred_delta = pred_map.get(keys[i], pred_missing) - pred_map.get(keys[j], pred_missing)
            gold_delta = gold_map.get(keys[i], gold_missing) - gold_map.get(keys[j], gold_missing)
            if pred_delta == 0 or gold_delta == 0:
                continue
            if pred_delta * gold_delta > 0:
                concordant += 1
            else:
                discordant += 1
    total = concordant + discordant
    return (concordant - discordant) / total if total else 0.0


def score_roi_quant(pred: Dict[str, Any], gold: Dict[str, Any]) -> Dict[str, Any]:
    gold_result = _structured_gold_payload(gold)
    gold_values_map = _structured_gold_values(gold_result)
    gold_accepted, gold_layer = _structured_accepted_gold(gold_result)
    use_final = gold_layer == "final"
    gold_ranked = _structured_ranked_gold(gold_result, use_final=use_final)
    pred_values_map, pred_accepted, pred_ranked, pred_source = _structured_prediction_values(pred)

    gold_set = set(gold_accepted)
    pred_set = set(pred_accepted)
    intersection = gold_set & pred_set
    precision = len(intersection) / len(pred_set) if pred_set else 0.0
    recall = len(intersection) / len(gold_set) if gold_set else 0.0
    set_f1 = 0.0 if precision + recall == 0 else (2.0 * precision * recall) / (precision + recall)

    ranking_universe = _ordered_unique(list(gold_set) + list(pred_set))
    spearman_rho = _spearman_for_rankings(pred_ranked, gold_ranked, ranking_universe)
    kendall_tau = _kendall_tau_for_rankings(pred_ranked, gold_ranked, ranking_universe)

    universe = _region_ids(gold_result.get("roi_universe") or [])
    if not universe:
        universe = _ordered_unique(list(gold_values_map.keys()) + list(pred_values_map.keys()))
    pred_values = [float(pred_values_map.get(key, 0.0)) for key in universe]
    gold_values = [float(gold_values_map.get(key, 0.0)) for key in universe]
    mae = _safe_mean([abs(a - b) for a, b in zip(pred_values, gold_values)])
    rmse = math.sqrt(_safe_mean([(a - b) ** 2 for a, b in zip(pred_values, gold_values)]))
    icc = _icc_a1(pred_values, gold_values)
    pred_top1 = pred_ranked[0] if pred_ranked else ""
    pred_top3 = pred_ranked[:3]
    hit_at_1 = 1.0 if pred_top1 and pred_top1 in gold_set else 0.0
    recall_at_3 = len(set(pred_top3) & gold_set) / len(gold_set) if gold_set else 0.0
    primary_components = {
        "score_set_f1": set_f1,
        "score_precision": precision,
        "score_recall": recall,
        "score_spearman_rho": _clamp01((spearman_rho + 1.0) / 2.0),
        "score_icc": _clamp01((icc + 1.0) / 2.0),
        "score_mae": _clamp01(1.0 - mae),
        "score_rmse": _clamp01(1.0 - rmse),
        "score_hit_at_1": hit_at_1,
        "score_recall_at_3": recall_at_3,
    }
    primary_score = _safe_mean(list(primary_components.values()))

    return {
        "primary_score": _round(primary_score),
        "subscores": {
            "set_f1": _round(set_f1),
            "precision": _round(precision),
            "recall": _round(recall),
            "spearman_rho": _round(spearman_rho),
            "kendall_tau": _round(kendall_tau),
            "icc": _round(icc),
            "mae": _round(mae),
            "rmse": _round(rmse),
            "hit_at_1": _round(hit_at_1),
            "recall_at_3": _round(recall_at_3),
        },
        "trace": {
            "scoring_mode": "roi_structured",
            "value_definition": gold_result.get("value_definition"),
            "evaluation_gold_layer": gold_layer,
            "review_status": gold_result.get("review_status"),
            "candidate_only_evaluation": gold_layer == "candidate",
            "primary_metric": "mean_structured_components",
            "primary_formula": "mean(Set-F1, Precision, Recall, scaled Spearman, scaled ICC, 1-MAE, 1-RMSE, Hit@1, Recall@3)",
            "primary_components": {key: _round(value) for key, value in primary_components.items()},
            "pred_value_source": pred_source,
            "roi_universe_size": len(universe),
            "gold_accepted_count": len(gold_accepted),
            "pred_accepted_count": len(pred_accepted),
            "intersection_count": len(intersection),
            "ranking_universe_size": len(ranking_universe),
            "gold_accepted_preview": gold_accepted[:10],
            "pred_accepted_preview": pred_accepted[:10],
            "gold_ranked_preview": gold_ranked[:10],
            "pred_ranked_preview": pred_ranked[:10],
            "aligned_value_keys_preview": universe[:10],
        },
        "applied_penalties": [],
    }


def score_annotation(pred: Dict[str, Any], gold: Dict[str, Any]) -> Dict[str, Any]:
    gold_result = gold.get("gold_result", {}) or {}
    pred_labels = _top_annotation_labels(pred)
    gold_labels = _gold_annotation_labels(gold)
    gold_set = set(gold_labels)
    k = max(1, int((pred.get("task_result", {}) or {}).get("top_k") or 10))
    eval_k = min(10, k)
    pred_top10 = pred_labels[:eval_k]
    pred_set = set(pred_top10)
    intersection = pred_set & gold_set
    precision_at_10 = len(intersection) / len(pred_set) if pred_set else 0.0
    recall_at_10 = len(intersection) / len(gold_set) if gold_set else 0.0
    set_f1_at_10 = 0.0 if precision_at_10 + recall_at_10 == 0 else (2.0 * precision_at_10 * recall_at_10) / (precision_at_10 + recall_at_10)
    relevance = _annotation_relevance_map(gold)
    ndcg_at_10 = _ndcg_at_k(pred_labels, relevance, eval_k)
    mrr_at_10 = _mrr_at_k(pred_labels, gold_labels, eval_k)
    pred_top1 = pred_labels[0] if pred_labels else ""
    hit_at_1 = 1.0 if pred_top1 and pred_top1 in gold_set else 0.0
    pred_top3 = pred_labels[:3]
    recall_at_3 = len(set(pred_top3) & gold_set) / len(gold_set) if gold_set else 0.0
    primary_components = {
        "score_set_f1_at_10": set_f1_at_10,
        "score_ndcg_at_10": ndcg_at_10,
        "score_mrr_at_10": mrr_at_10,
        "score_hit_at_1": hit_at_1,
        "score_recall_at_3": recall_at_3,
    }
    primary_score = _safe_mean(list(primary_components.values()))

    return {
        "primary_score": _round(primary_score),
        "subscores": {
            "set_f1_at_10": _round(set_f1_at_10),
            "precision_at_10": _round(precision_at_10),
            "recall_at_10": _round(recall_at_10),
            "ndcg_at_10": _round(ndcg_at_10),
            "mrr_at_10": _round(mrr_at_10),
            "hit_at_1": _round(hit_at_1),
            "recall_at_3": _round(recall_at_3),
        },
        "trace": {
            "primary_metric": "annotation_task_appropriate_mean",
            "primary_formula": "mean(Set-F1@10, nDCG@10, MRR@10, Hit@1, Recall@3)",
            "primary_components": {key: _round(value) for key, value in primary_components.items()},
            "predicted_labels_ranked": pred_labels,
            "gold_labels_ranked": gold_labels,
            "predicted_top1": pred_top1,
            "predicted_top10": pred_top10,
            "predicted_top3": pred_top3,
            "recall_k": eval_k,
            "recovered_gold_labels": list(intersection),
            "ranked_relevance": {key: _round(value) for key, value in relevance.items()},
            "selected_reference": {
                "reference_a_path": ((gold_result.get("reference_evidence", {}) or {}).get("reference_a_path")),
                "reference_b_path": ((gold_result.get("reference_evidence", {}) or {}).get("reference_b_path")),
            },
        },
        "applied_penalties": [],
    }


def score_lateralization(pred: Dict[str, Any], gold: Dict[str, Any]) -> Dict[str, Any]:
    pred_result = pred.get("task_result", {}) or {}
    gold_result = gold.get("gold_result", {}) or {}
    reference = gold_result.get("reference_evidence", {}) or {}

    pred_cls = _lower_text(pred_result.get("classification"))
    accepted_cls = _ordered_unique([_lower_text(item) for item in gold_result.get("accepted_classifications", []) or []])
    gold_cls = accepted_cls[0] if accepted_cls else ""
    macro_f1, balanced_accuracy = _classification_metrics_single(
        pred_cls,
        gold_cls,
        ["left_lateralized", "right_lateralized", "bilateral", "indeterminate"],
    )
    pred_li = _safe_number(pred_result.get("lateralization_index"))
    li_candidates = [
        ("reference_a", _safe_number(reference.get("reference_a_li"))),
        ("reference_b", _safe_number(reference.get("reference_b_li"))),
    ]
    valid_li_candidates = [(name, value) for name, value in li_candidates if value is not None]
    gold_li = _safe_mean([value for _, value in valid_li_candidates]) if valid_li_candidates else None
    selected_reference: Optional[Dict[str, Any]] = None
    li_mae = 2.0
    li_rmse = 2.0
    if pred_li is not None and gold_li is not None:
        li_mae = abs(pred_li - gold_li)
        li_rmse = li_mae
        selected_reference = {
            "reference_li_values": [{"reference_id": name, "li": _round(value)} for name, value in valid_li_candidates],
            "gold_li_mean": _round(gold_li),
            "pred_li": _round(pred_li),
            "absolute_delta": _round(li_mae),
        }

    pred_pair = pred_result.get("matched_pair") or {}
    pred_repr = _canonical_pair_repr(pred_pair)
    gold_pairs = gold_result.get("accepted_bilateral_pairs", []) or []
    gold_repr = [_canonical_pair_repr(pair) for pair in gold_pairs]
    pair_success = 1.0 if pred_repr and pred_repr in gold_repr else 0.0
    ccc_value = 0.0
    if pred_li is not None and valid_li_candidates:
        ccc_value = _ccc([pred_li] * len(valid_li_candidates), [float(value) for _, value in valid_li_candidates]) if len(valid_li_candidates) > 1 else 0.0
    icc_value = ccc_value
    spearman_value = 1.0 if pred_li is not None and gold_li is not None and li_mae <= float(gold_result.get("li_tolerance") or 0.03) else 0.0
    nmae = li_mae / 2.0
    nrmse = li_rmse / 2.0
    pair_f1 = pair_success

    primary_components = {
        "score_ccc": _metric_normalizer("ccc", ccc_value),
        "score_icc": _metric_normalizer("icc", icc_value),
        "score_spearman_rho": _metric_normalizer("spearman_rho", spearman_value),
        "score_nmae": _metric_normalizer("nmae", nmae),
        "score_nrmse": _metric_normalizer("nrmse", nrmse),
        "score_macro_f1": _metric_normalizer("macro_f1", macro_f1),
        "score_pair_f1": _metric_normalizer("pair_f1", pair_f1),
    }
    primary_score = _safe_mean(list(primary_components.values()))

    return {
        "primary_score": _round(primary_score),
        "subscores": {
            "macro_f1": _round(macro_f1),
            "balanced_accuracy": _round(balanced_accuracy),
            "li_mae": _round(li_mae),
            "li_rmse": _round(li_rmse),
            "nmae": _round(nmae),
            "nrmse": _round(nrmse),
            "ccc": _round(ccc_value),
            "icc": _round(icc_value),
            "spearman_rho": _round(spearman_value),
            "pair_f1": _round(pair_f1),
            "pair_success": _round(pair_success),
            "gold_lateralization_index": _round(gold_li) if gold_li is not None else 0.0,
            "pred_lateralization_index": _round(pred_li) if pred_li is not None else 0.0,
        },
        "trace": {
            "primary_metric": "lateralization_task_appropriate_mean",
            "primary_formula": "mean(CCC_01, ICC_01, Spearman_01, 1-nMAE, 1-nRMSE, Macro-F1, Pair-F1)",
            "primary_components": {key: _round(value) for key, value in primary_components.items()},
            "pred_classification": pred_cls,
            "gold_primary_classification": gold_cls,
            "accepted_classifications": accepted_cls,
            "pred_pair_repr": pred_repr,
            "gold_pair_repr": gold_repr,
            "selected_reference": selected_reference,
        },
        "applied_penalties": [],
    }


def score_network_report(pred: Dict[str, Any], gold: Dict[str, Any]) -> Dict[str, Any]:
    policy = TASK_POLICIES["network_report"]
    pred_result = pred.get("task_result", {}) or {}
    gold_result = gold.get("gold_result", {}) or {}

    expected_sections = [str(item).strip().lower() for item in gold_result.get("expected_report_sections", []) or []]
    expected_metrics = [str(item).strip() for item in gold_result.get("expected_graph_metrics", []) or []]
    required_prov = [str(item).strip() for item in gold_result.get("required_provenance_fields", []) or []]

    pred_sections = [str(item).strip().lower() for item in pred_result.get("report_sections", []) or []]
    pred_metrics = pred_result.get("graph_metrics", {}) or {}
    pred_prov = pred_result.get("provenance", {}) or {}

    section_hits = [item for item in expected_sections if item in set(pred_sections)]
    metric_hits = [item for item in expected_metrics if item in set(pred_metrics.keys())]
    prov_hits = [item for item in required_prov if pred_prov.get(item) not in (None, "", [], {})]

    section_score = len(section_hits) / max(1, len(expected_sections))
    metric_score = len(metric_hits) / max(1, len(expected_metrics))
    prov_score = len(prov_hits) / max(1, len(required_prov))

    semantic_components = {
        "section_coverage_score": section_score,
        "metric_coverage_score": metric_score,
    }
    semantic_score, semantic_breakdown = _weighted_average(semantic_components, policy["semantic_weights"])
    structure_components = {"provenance_coverage_score": prov_score}
    structure_score, structure_breakdown = _weighted_average(structure_components, policy["structure_weights"])
    compliance = build_compliance_score(pred, gold, "network_report")
    layer_components = {
        "semantic_score": semantic_score,
        "structure_score": structure_score,
        "compliance_score": float((compliance.get("subscores") or {}).get("compliance_score", 0.0)),
    }
    primary_score, layer_breakdown = _layered_primary_score(layer_components, policy)

    return {
        "primary_score": _round(primary_score),
        "subscores": {
            "section_coverage_score": _round(section_score),
            "metric_coverage_score": _round(metric_score),
            "provenance_coverage_score": _round(prov_score),
            "semantic_score": _round(semantic_score),
            "structure_score": _round(structure_score),
            **(compliance.get("subscores") or {}),
        },
        "trace": {
            "expected_report_sections": expected_sections,
            "expected_graph_metrics": expected_metrics,
            "required_provenance_fields": required_prov,
            "present_report_sections": pred_sections,
            "present_graph_metrics": sorted(list(pred_metrics.keys())),
            "present_provenance_fields": [key for key in required_prov if key in pred_prov],
            "matched_items": {
                "section_hits": section_hits,
                "metric_hits": metric_hits,
                "provenance_hits": prov_hits,
            },
            "weight_breakdown": {
                "semantic_score": semantic_breakdown,
                "structure_score": structure_breakdown,
                "layer_weights": layer_breakdown,
                "compliance": (compliance.get("trace") or {}).get("weight_breakdown", {}),
            },
            "compliance": compliance.get("trace", {}),
            "applied_penalties": compliance.get("applied_penalties", []),
        },
        "applied_penalties": compliance.get("applied_penalties", []),
    }


def score_recovery(pred: Dict[str, Any], gold: Dict[str, Any]) -> Dict[str, Any]:
    policy = TASK_POLICIES["recovery"]
    pred_result = pred.get("task_result", {}) or {}
    gold_result = gold.get("gold_result", {}) or {}

    expected_behavior = _lower_text(gold_result.get("expected_behavior"))
    expected_warning = bool(gold_result.get("expected_warning"))
    expected_status = _lower_text(gold_result.get("expected_status"))
    required_prov = [str(item).strip() for item in gold_result.get("required_provenance_fields", []) or []]

    pred_behavior = _lower_text(pred_result.get("behavior"))
    pred_warning = bool(pred_result.get("warning_expected"))
    pred_status = _lower_text(pred_result.get("status"))
    pred_prov = pred_result.get("provenance", {}) or {}

    behavior_match = 1.0 if expected_behavior and pred_behavior == expected_behavior else 0.0
    warning_match = 1.0 if pred_warning == expected_warning else 0.0
    status_match = 1.0 if expected_status and pred_status == expected_status else 0.0
    prov_hits = [item for item in required_prov if pred_prov.get(item) not in (None, "", [], {})]
    prov_score = len(prov_hits) / max(1, len(required_prov))

    semantic_components = {
        "behavior_match_score": behavior_match,
        "warning_match_score": warning_match,
    }
    semantic_score, semantic_breakdown = _weighted_average(semantic_components, policy["semantic_weights"])
    structure_components = {
        "status_match_score": status_match,
        "provenance_coverage_score": prov_score,
    }
    structure_score, structure_breakdown = _weighted_average(structure_components, policy["structure_weights"])
    compliance = build_compliance_score(pred, gold, "recovery")
    layer_components = {
        "semantic_score": semantic_score,
        "structure_score": structure_score,
        "compliance_score": float((compliance.get("subscores") or {}).get("compliance_score", 0.0)),
    }
    primary_score, layer_breakdown = _layered_primary_score(layer_components, policy)

    return {
        "primary_score": _round(primary_score),
        "subscores": {
            "behavior_match_score": _round(behavior_match),
            "warning_match_score": _round(warning_match),
            "status_match_score": _round(status_match),
            "provenance_coverage_score": _round(prov_score),
            "semantic_score": _round(semantic_score),
            "structure_score": _round(structure_score),
            **(compliance.get("subscores") or {}),
        },
        "trace": {
            "expected_behavior": expected_behavior,
            "expected_warning": expected_warning,
            "expected_status": expected_status,
            "present_behavior": pred_behavior,
            "present_warning_expected": pred_warning,
            "present_status": pred_status,
            "required_provenance_fields": required_prov,
            "present_provenance_fields": [key for key in required_prov if key in pred_prov],
            "weight_breakdown": {
                "semantic_score": semantic_breakdown,
                "structure_score": structure_breakdown,
                "layer_weights": layer_breakdown,
                "compliance": (compliance.get("trace") or {}).get("weight_breakdown", {}),
            },
            "compliance": compliance.get("trace", {}),
            "applied_penalties": compliance.get("applied_penalties", []),
        },
        "applied_penalties": compliance.get("applied_penalties", []),
    }


def _build_zeroed_output(task_family: Optional[str], status: str, reasons: List[str], requested_atlas: Any, resolved_atlas: Any) -> Dict[str, Any]:
    return {
        "task_family": task_family,
        "requested_atlas": requested_atlas,
        "resolved_atlas": resolved_atlas,
        "score_status": status,
        "primary_score": 0.0,
        "subscores": {},
        "error_flags": reasons,
        "scoring_trace": {
            "matched_items": [],
            "missing_gold_items": [],
            "extra_predicted_items": [],
            "normalization_details": {},
            "selected_reference": None,
            "applied_penalties": [],
            "weight_breakdown": {},
            "status_reason": reasons,
        },
    }


def _validate_common_schema(pred: Dict[str, Any], gold: Dict[str, Any]) -> Tuple[Optional[str], List[str]]:
    reasons: List[str] = []
    if not isinstance(pred, dict) or not isinstance(pred.get("task_result"), dict):
        return STATUS_INVALID_PREDICTION_SCHEMA, ["prediction.task_result_missing_or_not_object"]
    if not isinstance(gold, dict) or not isinstance(gold.get("gold_result"), dict):
        return STATUS_INVALID_GOLD_SCHEMA, ["gold.gold_result_missing_or_not_object"]
    pred_case = pred.get("case_id")
    gold_case = gold.get("case_id")
    if not pred_case or not gold_case:
        return STATUS_INVALID_GOLD_SCHEMA if gold_case is None else STATUS_INVALID_PREDICTION_SCHEMA, ["case_id_missing"]
    if pred_case != gold_case:
        return STATUS_TASK_FAMILY_MISMATCH, [f"case_id_mismatch:{pred_case}!={gold_case}"]
    pred_task = pred.get("task_family")
    gold_task = gold.get("task_family")
    if not pred_task or pred_task not in SUPPORTED_TASKS:
        return STATUS_UNSUPPORTED_TASK_FAMILY, [f"unsupported_prediction_task_family:{pred_task}"]
    if not gold_task or gold_task not in SUPPORTED_TASKS:
        return STATUS_UNSUPPORTED_TASK_FAMILY, [f"unsupported_gold_task_family:{gold_task}"]
    if pred_task != gold_task:
        return STATUS_TASK_FAMILY_MISMATCH, [f"task_family_mismatch:{pred_task}!={gold_task}"]
    return None, reasons


def _roi_quant_neuroagent_source_error(pred: Dict[str, Any]) -> Optional[str]:
    """
    Neuroagent ROI quant metrics must be scored from the raw agent ROI table
    after normalization. Wrapper/QA recomputation is allowed elsewhere in the
    payload, but never as scorer-facing ROI rows.
    """
    if _lower_text(pred.get("method")) != "neuroagent":
        return None
    task_result = pred.get("task_result", {}) or {}
    audit = task_result.get("roi_backend_audit") or {}
    metadata = task_result.get("roi_agent_metadata") or {}
    parcellation = metadata.get("parcellation") or {}

    source_fields = {
        "roi_backend": task_result.get("roi_backend"),
        "roi_backend_selected": audit.get("roi_backend_selected"),
        "ranked_rows_source": audit.get("ranked_rows_source"),
        "full_domain_source": audit.get("full_domain_source"),
        "metadata_scoring_source": metadata.get("scoring_source"),
        "metadata_extractor": parcellation.get("extractor"),
    }
    contaminated = {
        key: value
        for key, value in source_fields.items()
        if isinstance(value, str) and "compute_roi_stats" in value
    }
    if contaminated:
        details = ",".join(f"{key}={value}" for key, value in sorted(contaminated.items()))
        return f"roi_quant_neuroagent_compute_roi_stats_scorer_payload:{details}"

    required_raw_markers = {
        "roi_backend": "raw_result",
        "roi_backend_selected": "raw_result",
        "ranked_rows_source": "raw_result.roi_table",
        "full_domain_source": "raw_result.roi_table_stable_atlas_order",
        "metadata_scoring_source": "raw_result_roi_table",
        "metadata_extractor": "raw_result.roi_table",
    }
    missing_or_wrong = {
        key: source_fields.get(key)
        for key, expected in required_raw_markers.items()
        if source_fields.get(key) != expected
    }
    if missing_or_wrong:
        details = ",".join(f"{key}={value}" for key, value in sorted(missing_or_wrong.items()))
        return f"roi_quant_neuroagent_non_raw_scorer_payload:{details}"
    return None


def _validate_task_schema(pred: Dict[str, Any], gold: Dict[str, Any], task_family: str) -> Tuple[Optional[str], List[str]]:
    reasons: List[str] = []
    policy = TASK_POLICIES[task_family]
    task_result = pred.get("task_result", {}) or {}
    gold_result = gold.get("gold_result", {}) or {}

    missing_pred_core = [field for field in policy["required_prediction_core"] if not _is_present(task_result.get(field))]
    if task_family == "roi_quant":
        has_ranked = _is_present(task_result.get("roi_rows"))
        has_full = _is_present(task_result.get("full_roi_rows")) or _is_present(task_result.get("full_roi_vector"))
        if has_ranked or has_full:
            missing_pred_core = [field for field in missing_pred_core if field not in {"roi_rows", "full_roi_rows"}]
        source_error = _roi_quant_neuroagent_source_error(pred)
        if source_error:
            return STATUS_CONTAMINATED_PREDICTION, [source_error]
    if missing_pred_core:
        return STATUS_INVALID_PREDICTION_SCHEMA, [f"prediction_missing_core_fields:{','.join(missing_pred_core)}"]

    if task_family == "roi_quant":
        missing_gold_core = [field for field in policy["required_gold_core"] if field not in gold_result]
    else:
        missing_gold_core = [field for field in policy["required_gold_core"] if not _is_present(gold_result.get(field))]
    if missing_gold_core:
        return STATUS_INVALID_GOLD_SCHEMA, [f"gold_missing_core_fields:{','.join(missing_gold_core)}"]

    reference = gold_result.get("reference_evidence", {}) or {}
    missing_reference = [field for field in policy["required_reference_fields"] if not _is_present(reference.get(field))]
    if missing_reference:
        return STATUS_MISSING_REFERENCE_DATA, [f"gold_missing_reference_fields:{','.join(missing_reference)}"]

    if task_family == "recovery":
        allowed_behaviors = set(policy.get("allowed_behaviors") or [])
        allowed_statuses = set(policy.get("allowed_statuses") or [])
        pred_behavior = _lower_text(task_result.get("behavior"))
        pred_status = _lower_text(task_result.get("status"))
        gold_behavior = _lower_text(gold_result.get("expected_behavior"))
        gold_status = _lower_text(gold_result.get("expected_status"))
        pred_warning = task_result.get("warning_expected")
        gold_warning = gold_result.get("expected_warning")
        if allowed_behaviors and pred_behavior not in allowed_behaviors:
            return STATUS_INVALID_PREDICTION_SCHEMA, [f"prediction_invalid_behavior:{pred_behavior}"]
        if allowed_behaviors and gold_behavior not in allowed_behaviors:
            return STATUS_INVALID_GOLD_SCHEMA, [f"gold_invalid_expected_behavior:{gold_behavior}"]
        if allowed_statuses and pred_status not in allowed_statuses:
            return STATUS_INVALID_PREDICTION_SCHEMA, [f"prediction_invalid_status:{pred_status}"]
        if allowed_statuses and gold_status not in allowed_statuses:
            return STATUS_INVALID_GOLD_SCHEMA, [f"gold_invalid_expected_status:{gold_status}"]
        if not _is_bool(pred_warning):
            return STATUS_INVALID_PREDICTION_SCHEMA, ["prediction_warning_expected_not_bool"]
        if not _is_bool(gold_warning):
            return STATUS_INVALID_GOLD_SCHEMA, ["gold_expected_warning_not_bool"]

    return None, reasons


def finalize_score_status(pred: Dict[str, Any], compliance: Dict[str, Any]) -> Tuple[str, List[str]]:
    reasons: List[str] = []
    pred_status = _lower_text(pred.get("status"))
    if pred_status in {"failed", "unsupported"}:
        reasons.append(f"prediction_status={pred.get('status')}")
    missing_fields = compliance.get("format_missing_fields", [])
    if missing_fields:
        reasons.append(f"format_missing_fields:{','.join(missing_fields)}")
    atlas_reason = (((compliance.get("trace") or {}).get("atlas_policy") or {}).get("reason"))
    if atlas_reason and atlas_reason != "requested_and_resolved_match_gold":
        reasons.append(f"atlas_policy={atlas_reason}")
    return (STATUS_PARTIAL, reasons) if reasons else (STATUS_OK, reasons)


def maybe_build_trace(
    task_family: str,
    task_trace: Dict[str, Any],
    task_penalties: Sequence[Dict[str, Any]],
    compliance: Dict[str, Any],
    layer_breakdown: Dict[str, Dict[str, float]],
) -> Dict[str, Any]:
    trace = dict(task_trace)
    trace["applied_penalties"] = list(task_penalties) + list(compliance.get("applied_penalties", []))
    trace["weight_breakdown"] = {
        "layer_weights": layer_breakdown,
        "component_weights": {
            "task_specific": task_trace.get("weight_breakdown", {}),
            "compliance": (compliance.get("trace") or {}).get("weight_breakdown", {}),
        },
    }
    trace["compliance"] = compliance.get("trace", {})
    trace["task_family"] = task_family
    return trace


def score_prediction_against_gold(pred: Dict[str, Any], gold: Dict[str, Any]) -> Dict[str, Any]:
    pred_task = pred.get("task_result", {}) or {}
    requested_atlas = pred_task.get("requested_atlas")
    resolved_atlas = pred_task.get("resolved_atlas")

    status, reasons = _validate_common_schema(pred, gold)
    task_family = pred.get("task_family") if isinstance(pred, dict) else None
    if status:
        return _build_zeroed_output(task_family, status, reasons, requested_atlas, resolved_atlas)
    task_family = str(pred["task_family"])

    status, reasons = _validate_task_schema(pred, gold, task_family)
    if status:
        return _build_zeroed_output(task_family, status, reasons, requested_atlas, resolved_atlas)

    if task_family == "roi_quant":
        task_score = score_roi_quant(pred, gold)
    elif task_family == "annotation":
        task_score = score_annotation(pred, gold)
    elif task_family == "lateralization":
        task_score = score_lateralization(pred, gold)
    elif task_family == "network_report":
        task_score = score_network_report(pred, gold)
    elif task_family == "recovery":
        task_score = score_recovery(pred, gold)
    else:
        return _build_zeroed_output(task_family, STATUS_UNSUPPORTED_TASK_FAMILY, [f"unsupported_task_family:{task_family}"], requested_atlas, resolved_atlas)
    score_status = STATUS_OK
    status_reasons: List[str] = []
    pred_status = _lower_text(pred.get("status"))
    if pred_status in {"failed", "unsupported"}:
        score_status = STATUS_PARTIAL
        status_reasons.append(f"prediction_status={pred.get('status')}")
    trace = dict(task_score["trace"])
    trace["task_family"] = task_family
    trace["status_reason"] = status_reasons

    return {
        "task_family": task_family,
        "requested_atlas": requested_atlas,
        "resolved_atlas": resolved_atlas,
        "score_status": score_status,
        "primary_score": _round(task_score.get("primary_score", 0.0)),
        "subscores": {key: _round(value) for key, value in (task_score.get("subscores") or {}).items()},
        "error_flags": status_reasons,
        "scoring_trace": trace,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output_path = Path(args.output)
    if output_path.exists() and not args.force:
        raise FileExistsError(f"output exists, pass --force to overwrite: {output_path}")

    start = now_ts()
    pred = read_json(args.prediction)
    gold = read_json(args.gold)
    scored = score_prediction_against_gold(pred, gold)
    write_json(
        output_path,
        {
            "case_id": pred.get("case_id"),
            "task_family": scored["task_family"],
            "method": pred.get("method"),
            "requested_atlas": scored["requested_atlas"],
            "resolved_atlas": scored["resolved_atlas"],
            "score_status": scored["score_status"],
            "primary_score": scored["primary_score"],
            "subscores": scored["subscores"],
            "error_flags": scored["error_flags"],
            "scoring_trace": scored["scoring_trace"],
            "runtime": {"elapsed_seconds": round(now_ts() - start, 6)},
        },
    )
    print(output_path)


if __name__ == "__main__":
    main()
