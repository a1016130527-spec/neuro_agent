#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
BENCHMARKS_DIR = SCRIPT_DIR.parent
REPO_ROOT = BENCHMARKS_DIR.parent
LIB_DIR = BENCHMARKS_DIR / "runtime" / "lib"
SCORING_DIR = BENCHMARKS_DIR / "scoring"
for candidate in (str(LIB_DIR), str(SCORING_DIR), str(BENCHMARKS_DIR), str(REPO_ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from runtime_common import normalize_label, write_json
from score_case import score_prediction_against_gold


def _read_jsonl_map(path: Path) -> Dict[str, Dict[str, Any]]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        out[item["case_id"]] = item
    return out


def _load_semantic_map(path: Path) -> Dict[str, Dict[str, Any]]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    by_label = {row["canonical_label"]: row for row in rows}
    for row in rows:
        for alias in str(row.get("aliases") or "").split(";"):
            canonical = normalize_label(alias).get("canonical_label")
            if canonical:
                by_label.setdefault(canonical, row)
    return by_label


def _round(value: float) -> float:
    return round(float(value), 6)


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, float(value))) if math.isfinite(float(value)) else 0.0


def _safe_number(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _prediction_annotation_records(pred: Dict[str, Any]) -> List[Dict[str, Any]]:
    task = pred.get("task_result", {}) or {}
    rows = task.get("annotations") or task.get("top_annotations") or []
    return sorted(
        [dict(row or {}) for row in rows],
        key=lambda row: (
            int(row.get("rank") or 10**9),
            str(row.get("normalized_label") or row.get("canonical_label") or row.get("roi_name") or ""),
        ),
    )


def _prediction_annotation_labels(pred: Dict[str, Any]) -> List[str]:
    rows = _prediction_annotation_records(pred)
    labels = []
    seen = set()
    for row in rows:
        label = normalize_label(row.get("normalized_label") or row.get("canonical_label") or row.get("roi_name") or "").get("canonical_label")
        if label and label not in seen:
            labels.append(label)
            seen.add(label)
    return labels


def _meta(label: str, semantic_map: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    canonical = normalize_label(label).get("canonical_label") or ""
    if canonical in semantic_map:
        return semantic_map[canonical]
    for key, row in semantic_map.items():
        if canonical and (key.startswith(canonical + " ") or canonical.startswith(key + " ")):
            return row
    return {}


def _annotation_relevance(label: str, gold_v2: Dict[str, Any], semantic_map: Dict[str, Dict[str, Any]]) -> int:
    canonical = normalize_label(label).get("canonical_label")
    pred_meta = _meta(label, semantic_map)
    best = 0
    for item in gold_v2.get("accepted_labels") or []:
        rel = int(item.get("relevance") or 0)
        if item.get("label") and canonical == normalize_label(item.get("label")).get("canonical_label"):
            best = max(best, rel)
        if item.get("canonical_region") and item.get("canonical_region") == pred_meta.get("canonical_region"):
            if not item.get("canonical_network") or item.get("canonical_network") == pred_meta.get("canonical_network"):
                best = max(best, rel)
        if item.get("canonical_network") and item.get("canonical_network") == pred_meta.get("canonical_network"):
            best = max(best, min(rel, 1))
        if item.get("parent_region") and item.get("parent_region") == pred_meta.get("parent_region"):
            best = max(best, rel)
    return min(best, 3)


def _relation_score(gold_label: str, pred_label: str, semantic_map: Dict[str, Dict[str, Any]]) -> float:
    g = _meta(gold_label, semantic_map)
    p = _meta(pred_label, semantic_map)
    gc = normalize_label(gold_label).get("canonical_label")
    pc = normalize_label(pred_label).get("canonical_label")
    if gc and gc == pc:
        return 1.0
    if g and p and g.get("canonical_region") and g.get("canonical_region") == p.get("canonical_region"):
        return 2.0 / 3.0
    if g and p and g.get("parent_region") and g.get("parent_region") == p.get("parent_region"):
        return 1.0 / 3.0
    if g and p and g.get("canonical_network") and g.get("canonical_network") == p.get("canonical_network"):
        return 1.0 / 3.0
    return 0.0


def _dcg(rels: Sequence[int]) -> float:
    return sum(((2.0 ** rel) - 1.0) / math.log2(idx + 2.0) for idx, rel in enumerate(rels))


EXPLANATION_KEYWORDS = {
    "region": [
        "region",
        "brain region",
        "parcel",
        "area",
        "cortex",
        "precuneus",
        "cingulate",
        "parietal",
        "frontal",
        "temporal",
        "occipital",
        "insula",
        "hippocampus",
        "thalamus",
    ],
    "network": [
        "network",
        "system",
        "control",
        "default",
        "dorsal attention",
        "salience",
        "somatomotor",
        "visual",
        "limbic",
        "ventral attention",
    ],
    "evidence": ["evidence", "roi", "rank", "ranked", "value", "mean", "mean_abs", "activation", "signal", "coverage", "top"],
    "hemisphere": ["left", "right", "bilateral", "hemisphere", "lateralized", "midline"],
    "limitation": ["atlas-dependent", "atlas dependent", "limitation", "uncertainty", "caution", "not causal", "interpret with caution", "boundary"],
}


def _join_text_fields(row: Dict[str, Any], fields: List[str]) -> str:
    return " ".join(str(row.get(field) or "") for field in fields).lower()


def _has_any_keyword(text: str, keywords: List[str]) -> bool:
    text = text.lower()
    return any(keyword.lower() in text for keyword in keywords)


def _field_text_matches(value: Any, text: str) -> bool:
    value_text = str(value or "").replace("_", " ").strip().lower()
    return bool(value_text and value_text in text.lower())


def _score_annotation_explanation(records: List[Dict[str, Any]]) -> Dict[str, float]:
    top = records[:10]
    if not top:
        return {
            "region_explanation_keyword_score": 0.0,
            "network_explanation_keyword_score": 0.0,
            "evidence_binding_keyword_score": 0.0,
            "hemisphere_keyword_score": 0.0,
            "limitation_keyword_score": 0.0,
            "explanation_quality_score": 0.0,
            "qc_traceability_score": 0.0,
        }

    region_hits = 0
    network_hits = 0
    evidence_hits = 0
    hemisphere_hits = 0
    traceability_hits = 0
    for row in top:
        text = _join_text_fields(
            row,
            [
                "functional_description",
                "region_description",
                "description",
                "interpretation",
                "network_interpretation",
                "spatial_evidence_summary",
                "uncertainty_or_limitation",
            ],
        )
        if row.get("canonical_region") and (_field_text_matches(row.get("canonical_region"), text) or _has_any_keyword(text, EXPLANATION_KEYWORDS["region"])):
            region_hits += 1
        elif _has_any_keyword(text, EXPLANATION_KEYWORDS["region"]):
            region_hits += 1

        if row.get("canonical_network") and (_field_text_matches(row.get("canonical_network"), text) or _has_any_keyword(text, EXPLANATION_KEYWORDS["network"])):
            network_hits += 1
        elif _has_any_keyword(text, EXPLANATION_KEYWORDS["network"]):
            network_hits += 1

        if (
            row.get("evidence_value") is not None
            or row.get("evidence_rank") is not None
            or row.get("source_roi_key")
            or _has_any_keyword(text, EXPLANATION_KEYWORDS["evidence"])
        ):
            evidence_hits += 1

        hemi = str(row.get("hemisphere") or "").lower()
        if hemi in {"left", "right", "bilateral", "midline_or_unknown", "midline"} or _has_any_keyword(text, EXPLANATION_KEYWORDS["hemisphere"]):
            hemisphere_hits += 1

        trace_fields = ["rank", "normalized_label", "evidence_value", "evidence_rank", "source_roi_key", "explanation_mode"]
        traceability_hits += sum(1 for field in trace_fields if row.get(field) not in (None, "")) / len(trace_fields)

    limitation_text = " ".join(_join_text_fields(row, ["uncertainty_or_limitation", "limitations", "warning", "caveat"]) for row in top)
    limitation_score = 1.0 if _has_any_keyword(limitation_text, EXPLANATION_KEYWORDS["limitation"]) else 0.0
    components = {
        "region_explanation_keyword_score": region_hits / len(top),
        "network_explanation_keyword_score": network_hits / len(top),
        "evidence_binding_keyword_score": evidence_hits / len(top),
        "hemisphere_keyword_score": hemisphere_hits / len(top),
        "limitation_keyword_score": limitation_score,
    }
    components["explanation_quality_score"] = sum(components.values()) / len(components)
    components["qc_traceability_score"] = traceability_hits / len(top)
    return components


def score_annotation_semantic(pred: Dict[str, Any], gold: Dict[str, Any], gold_v2: Dict[str, Any], semantic_map: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    exact = score_prediction_against_gold(pred, gold)
    records = _prediction_annotation_records(pred)
    pred_labels = []
    seen = set()
    for row in records:
        label = normalize_label(row.get("normalized_label") or row.get("canonical_label") or row.get("roi_name") or "").get("canonical_label")
        if label and label not in seen:
            pred_labels.append(label)
            seen.add(label)
    exact_labels = [normalize_label(x).get("canonical_label") for x in gold_v2.get("exact_labels") or [] if x]
    top10 = pred_labels[:10]
    rels = [_annotation_relevance(label, gold_v2, semantic_map) for label in top10]
    soft_precision = sum(rel / 3.0 for rel in rels) / 10.0
    if exact_labels:
        soft_recall = sum(max((_relation_score(g, p, semantic_map) for p in top10), default=0.0) for g in exact_labels) / len(exact_labels)
    else:
        soft_recall = 0.0
    soft_f1 = 0.0 if soft_precision + soft_recall == 0 else (2.0 * soft_precision * soft_recall) / (soft_precision + soft_recall)
    ideal = sorted([int(item.get("relevance") or 0) for item in gold_v2.get("accepted_labels") or []], reverse=True)[:10]
    ndcg = 0.0 if _dcg(ideal) <= 0 else _clip01(_dcg(rels) / _dcg(ideal))
    mrr_rel2 = next((1.0 / (idx + 1) for idx, rel in enumerate(rels) if rel >= 2), 0.0)
    exact_hit_at_1 = 1.0 if rels and rels[0] == 3 else 0.0
    semantic_hit_at_1 = 1.0 if rels and rels[0] >= 2 else 0.0
    semantic_recall_at_3 = sum(max((_relation_score(g, p, semantic_map) for p in pred_labels[:3]), default=0.0) for g in exact_labels) / len(exact_labels) if exact_labels else 0.0
    grounding_components = {
        "soft_set_f1_at_10": soft_f1,
        "ndcg_at_10_graded": ndcg,
        "mrr_at_10_rel2": mrr_rel2,
        "semantic_hit_at_1": semantic_hit_at_1,
        "semantic_recall_at_3": semantic_recall_at_3,
    }
    label_grounding_score = sum(grounding_components.values()) / len(grounding_components)
    explanation_components = _score_annotation_explanation(records)
    explanation_quality_score = explanation_components["explanation_quality_score"]
    annotation_primary_v3 = (label_grounding_score + explanation_quality_score) / 2.0
    return {
        "case_id": pred.get("case_id"),
        "task_family": "annotation",
        "method": pred.get("method"),
        "exact_primary": exact.get("primary_score", 0.0),
        "semantic_primary_old": _round(label_grounding_score),
        "semantic_primary": _round(annotation_primary_v3),
        "label_grounding_score": _round(label_grounding_score),
        "explanation_quality_score": _round(explanation_quality_score),
        "annotation_primary_v3": _round(annotation_primary_v3),
        "subscores": {k: _round(v) for k, v in grounding_components.items()}
        | {k: _round(v) for k, v in explanation_components.items()}
        | {"exact_hit_at_1": _round(exact_hit_at_1)},
        "trace": {
            "scoring_mode": "annotation_v3_label_grounding_plus_explanation_keywords",
            "predicted_labels": pred_labels,
            "relevance_by_rank": rels,
            "exact_labels": exact_labels,
        },
    }


def _prediction_pair_id(pred: Dict[str, Any], semantic_map: Dict[str, Dict[str, Any]]) -> Optional[str]:
    pair = (pred.get("task_result", {}) or {}).get("matched_pair") or {}
    labels = [pair.get("left_roi_name") or pair.get("left"), pair.get("right_roi_name") or pair.get("right")]
    ids = []
    for label in labels:
        meta = _meta(label or "", semantic_map)
        if meta.get("bilateral_pair_id"):
            ids.append(meta["bilateral_pair_id"])
    return ids[0] if ids else None


def _pair_relevance(pred: Dict[str, Any], gold_v2: Dict[str, Any], semantic_map: Dict[str, Dict[str, Any]]) -> int:
    pair = (pred.get("task_result", {}) or {}).get("matched_pair") or {}
    pair_id = _prediction_pair_id(pred, semantic_map)
    left_meta = _meta(pair.get("left_roi_name") or pair.get("left") or "", semantic_map)
    best = 0
    for item in gold_v2.get("accepted_pairs") or []:
        rel = int(item.get("relevance") or 0)
        if item.get("pair_id") and pair_id == item.get("pair_id"):
            best = max(best, rel)
        if item.get("canonical_region") and item.get("canonical_region") == left_meta.get("canonical_region"):
            best = max(best, rel)
        if item.get("parent_region") and item.get("parent_region") == left_meta.get("parent_region"):
            best = max(best, rel)
    return min(best, 3)


def score_lateralization_semantic(pred: Dict[str, Any], gold: Dict[str, Any], gold_v2: Dict[str, Any], semantic_map: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    exact = score_prediction_against_gold(pred, gold)
    task = pred.get("task_result", {}) or {}
    rel = _pair_relevance(pred, gold_v2, semantic_map)
    pair_score = rel / 3.0
    pred_li = _safe_number(task.get("lateralization_index"))
    gold_li = _safe_number(gold_v2.get("gold_li"))
    li_error_score = 0.0 if pred_li is None or gold_li is None else _clip01(1.0 - abs(pred_li - gold_li) / 2.0)
    li_error_score_adjusted = pair_score * li_error_score
    pred_cls = str(task.get("classification") or "").strip().lower()
    gold_cls = str(gold_v2.get("gold_classification") or "").strip().lower()
    classification_score = 1.0 if pred_cls and pred_cls == gold_cls else 0.0
    classification_score_adjusted = pair_score * classification_score
    components = {
        "pair_relevance_score": pair_score,
        "li_error_score_adjusted": li_error_score_adjusted,
        "classification_score_adjusted": classification_score_adjusted,
        "score_nmae_adjusted": li_error_score_adjusted,
        "score_nrmse_adjusted": li_error_score_adjusted,
    }
    semantic_primary = sum(components.values()) / len(components)
    return {
        "case_id": pred.get("case_id"),
        "task_family": "lateralization",
        "method": pred.get("method"),
        "exact_primary": exact.get("primary_score", 0.0),
        "semantic_primary": _round(semantic_primary),
        "subscores": {k: _round(v) for k, v in components.items()}
        | {
            "pair_relevance": rel,
            "li_error_score": _round(li_error_score),
            "classification_score": _round(classification_score),
            "pred_lateralization_index": _round(pred_li) if pred_li is not None else None,
            "gold_lateralization_index": _round(gold_li) if gold_li is not None else None,
        },
        "trace": {"pred_pair_id": _prediction_pair_id(pred, semantic_map), "accepted_pairs": gold_v2.get("accepted_pairs") or []},
    }


def score_file(args: argparse.Namespace, task_family: str) -> None:
    pred = json.loads(Path(args.prediction).read_text(encoding="utf-8"))
    gold = json.loads(Path(args.gold).read_text(encoding="utf-8"))
    semantic_map = _load_semantic_map(Path(args.semantic_map))
    gold_v2 = _read_jsonl_map(Path(args.semantic_gold))[pred["case_id"]]
    if task_family == "annotation":
        out = score_annotation_semantic(pred, gold, gold_v2, semantic_map)
    else:
        out = score_lateralization_semantic(pred, gold, gold_v2, semantic_map)
    write_json(args.output, out)
    print(args.output)


def build_parser(task_family: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--gold", required=True)
    parser.add_argument("--semantic-gold", required=True)
    parser.add_argument("--semantic-map", default="benchmarks/metadata/atlas_semantic_label_map.csv")
    parser.add_argument("--output", required=True)
    return parser
