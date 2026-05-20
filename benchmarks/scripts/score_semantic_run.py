#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

SCRIPT_DIR = Path(__file__).resolve().parent
BENCHMARKS_DIR = SCRIPT_DIR.parent
REPO_ROOT = BENCHMARKS_DIR.parent
for candidate in (str(SCRIPT_DIR), str(BENCHMARKS_DIR), str(REPO_ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from semantic_scoring import _read_jsonl_map, _load_semantic_map, score_annotation_semantic, score_lateralization_semantic


def _gold_path(raw: str) -> Path:
    path = Path(raw)
    if path.exists():
        return path
    candidate = REPO_ROOT / raw
    if candidate.exists():
        return candidate
    if raw.startswith("benchmarks/gold/"):
        candidate = REPO_ROOT / raw.replace("benchmarks/gold/", "benchmarks/data/gold/", 1)
        if candidate.exists():
            return candidate
    marker = "/benchmarks/gold/"
    if marker in raw:
        candidate = REPO_ROOT / "benchmarks" / "data" / "gold" / raw.split(marker, 1)[1]
        if candidate.exists():
            return candidate
    raise FileNotFoundError(raw)


def _manifest_gold_map(manifest: Path) -> Dict[str, Path]:
    out = {}
    with manifest.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["case_id"]] = _gold_path(row.get("resolved_gold_path") or row.get("gold_path") or "")
    return out


def _mean(values: List[Any]) -> float | None:
    xs = []
    for value in values:
        try:
            x = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(x):
            xs.append(x)
    return round(sum(xs) / len(xs), 6) if xs else None


def _parse_prediction_stem(stem: str) -> Dict[str, Any]:
    parts = stem.split(".")
    out = {
        "case_id": parts[0] if parts else "",
        "policy": parts[1] if len(parts) > 1 else "",
        "roi_positive_only": "",
        "threshold_policy": "",
        "top_k_sort_basis": "",
        "label_canonicalization": "",
    }
    for token in parts[2:]:
        if token.startswith("pos"):
            out["roi_positive_only"] = token.replace("pos", "", 1)
        elif token.startswith("thr-"):
            out["threshold_policy"] = token.replace("thr-", "", 1)
        elif token.startswith("sort-"):
            out["top_k_sort_basis"] = token.replace("sort-", "", 1).replace("-", "_")
        elif token.startswith("canon-"):
            out["label_canonicalization"] = token.replace("canon-", "", 1).replace("-", "_")
    return out


def _method_variant(method: str, meta: Dict[str, Any]) -> str:
    parts = []
    if meta.get("roi_positive_only") != "":
        parts.append(f"pos{meta['roi_positive_only']}")
    if meta.get("threshold_policy"):
        parts.append(f"thr-{meta['threshold_policy']}")
    if meta.get("top_k_sort_basis"):
        parts.append(f"sort-{meta['top_k_sort_basis']}")
    if meta.get("label_canonicalization"):
        parts.append(f"canon-{meta['label_canonicalization']}")
    return method if not parts else f"{method}_{'_'.join(parts)}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-family", required=True, choices=["annotation", "lateralization"])
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--manifest", default="benchmarks/data/manifests/data500.csv")
    parser.add_argument("--semantic-map", default="benchmarks/metadata/atlas_semantic_label_map.csv")
    parser.add_argument("--semantic-gold", required=True)
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = Path(args.output_dir) if args.output_dir else run_dir / "semantic_scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    gold_paths = _manifest_gold_map(Path(args.manifest))
    semantic_map = _load_semantic_map(Path(args.semantic_map))
    semantic_gold = _read_jsonl_map(Path(args.semantic_gold))
    records: List[Dict[str, Any]] = []
    skip_dirs = {"logs", "scores", "semantic_scores", "semantic_scores_v2", "neuroagent_raw", out_dir.name}
    for method_dir in sorted(p for p in run_dir.iterdir() if p.is_dir() and p.name not in skip_dirs):
        for pred_path in sorted(method_dir.glob("*.json")):
            pred = json.loads(pred_path.read_text(encoding="utf-8"))
            case_id = pred.get("case_id")
            if case_id not in semantic_gold:
                continue
            gold = json.loads(gold_paths[case_id].read_text(encoding="utf-8"))
            if args.task_family == "annotation":
                scored = score_annotation_semantic(pred, gold, semantic_gold[case_id], semantic_map)
            else:
                scored = score_lateralization_semantic(pred, gold, semantic_gold[case_id], semantic_map)
            stem_meta = _parse_prediction_stem(pred_path.stem)
            policy = stem_meta["policy"]
            positive = stem_meta["roi_positive_only"]
            record = {
                "case_id": case_id,
                "method": method_dir.name,
                "method_variant": _method_variant(method_dir.name, stem_meta),
                "policy": policy,
                "roi_positive_only": positive,
                "threshold_policy": stem_meta["threshold_policy"],
                "top_k_sort_basis": stem_meta["top_k_sort_basis"],
                "label_canonicalization": stem_meta["label_canonicalization"],
                "exact_primary": scored.get("exact_primary"),
                "semantic_primary_old": scored.get("semantic_primary_old"),
                "label_grounding_score": scored.get("label_grounding_score"),
                "explanation_quality_score": scored.get("explanation_quality_score"),
                "annotation_primary_v3": scored.get("annotation_primary_v3"),
                "semantic_primary": scored.get("semantic_primary"),
            }
            record.update(scored.get("subscores") or {})
            records.append(record)
            (out_dir / f"{pred_path.stem}.semantic_score.json").write_text(json.dumps(scored, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not records:
        raise SystemExit("no semantic records produced")
    fields = sorted({key for row in records for key in row})
    with (out_dir / "semantic_case_scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    summary = []
    grouping = {
        (
            row["method"],
            row.get("method_variant"),
            row.get("policy"),
            row.get("roi_positive_only"),
            row.get("threshold_policy"),
            row.get("top_k_sort_basis"),
            row.get("label_canonicalization"),
        )
        for row in records
    }
    for key in sorted(grouping):
        subset = [
            row
            for row in records
            if (
                row["method"],
                row.get("method_variant"),
                row.get("policy"),
                row.get("roi_positive_only"),
                row.get("threshold_policy"),
                row.get("top_k_sort_basis"),
                row.get("label_canonicalization"),
            )
            == key
        ]
        item = {
            "method": key[0],
            "method_variant": key[1],
            "policy": key[2],
            "roi_positive_only": key[3],
            "threshold_policy": key[4],
            "top_k_sort_basis": key[5],
            "label_canonicalization": key[6],
            "n": len(subset),
        }
        for field in fields:
            if field in {"case_id", "method", "method_variant", "policy", "roi_positive_only", "threshold_policy", "top_k_sort_basis", "label_canonicalization"}:
                continue
            item[f"mean_{field}"] = _mean([row.get(field) for row in subset])
        summary.append(item)
    summary_fields = sorted({key for row in summary for key in row})
    with (out_dir / "semantic_method_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summary)
    print(out_dir / "semantic_case_scores.csv")
    print(out_dir / "semantic_method_summary.csv")


if __name__ == "__main__":
    main()
