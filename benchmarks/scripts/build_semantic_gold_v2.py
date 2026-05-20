#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
BENCHMARKS_DIR = SCRIPT_DIR.parent
REPO_ROOT = BENCHMARKS_DIR.parent
LIB_DIR = BENCHMARKS_DIR / "runtime" / "lib"
for candidate in (str(LIB_DIR), str(BENCHMARKS_DIR), str(REPO_ROOT)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from runtime_common import _existing_path, normalize_label, read_json


NETWORKS = {
    "Vis": "visual",
    "SomMot": "somatomotor",
    "DorsAttn": "dorsal_attention",
    "SalVentAttn": "salience_ventral_attention",
    "Limbic": "limbic",
    "Cont": "control",
    "Default": "default",
}

REGION_MAP = {
    "pCun": ("precuneus", "medial_parietal"),
    "PCun": ("precuneus", "medial_parietal"),
    "PrCv": ("precentral_vertex", "medial_parietal"),
    "Prcv": ("precentral_vertex", "medial_parietal"),
    "Cing": ("cingulate", "medial_frontal"),
    "Par": ("parietal", "lateral_parietal"),
    "PFCl": ("lateral_prefrontal", "prefrontal"),
    "PFCmp": ("medial_prefrontal", "prefrontal"),
    "PFC": ("prefrontal", "prefrontal"),
    "Temp": ("temporal", "temporal"),
    "TempOccPar": ("temporo_occipital_parietal", "association_cortex"),
    "ParOper": ("parietal_operculum", "opercular"),
    "FrOperIns": ("frontal_operculum_insula", "opercular_insular"),
    "Med": ("medial", "medial_cortex"),
    "Post": ("posterior", "posterior_cortex"),
    "FEF": ("frontal_eye_field", "frontal"),
    "OFC": ("orbitofrontal", "prefrontal"),
    "TempPole": ("temporal_pole", "temporal"),
    "Vis": ("visual_cortex", "occipital"),
    "SomMot": ("somatomotor_cortex", "sensorimotor"),
}


def _tokenize_label(raw_label: str) -> Dict[str, str]:
    m = re.match(r"7Networks_(LH|RH)_([^_]+)(?:_([^_]+))?(?:_([^_]+))?", raw_label)
    if not m:
        return {}
    hemi, network, region, index = m.groups()
    if region is None:
        region = network
    if index is None:
        index = "1"
    return {
        "hemisphere": "left" if hemi == "LH" else "right",
        "network_raw": network,
        "network": NETWORKS.get(network, network.lower()),
        "region_raw": region,
        "index": index,
    }


def _semantic_row(atlas_name: str, atlas_version: str, label_id: int, raw_label: str) -> Dict[str, Any]:
    norm = normalize_label(raw_label)
    parts = _tokenize_label(raw_label)
    region_raw = parts.get("region_raw") or ""
    canonical_region, parent_region = REGION_MAP.get(region_raw, (region_raw.lower() or norm.get("region_family"), region_raw.lower() or norm.get("region_family")))
    network = parts.get("network") or ""
    region_key = canonical_region.replace("_", "")
    network_key = network.replace("_", "")
    index = parts.get("index") or "1"
    pair_id = f"{atlas_name}_{network_key}_{region_key}_{index}".lower()
    aliases = sorted(
        {
            raw_label,
            norm.get("canonical_label") or "",
            canonical_region,
            canonical_region.replace("_", " "),
            f"{network} {canonical_region}".replace("_", " "),
            parent_region,
        }
        - {""}
    )
    return {
        "atlas_name": atlas_name,
        "atlas_version": atlas_version,
        "label_id": label_id,
        "raw_label": raw_label,
        "canonical_label": norm.get("canonical_label"),
        "canonical_region": canonical_region,
        "canonical_network": network,
        "parent_region": parent_region,
        "hemisphere": parts.get("hemisphere") or norm.get("hemisphere"),
        "bilateral_pair_id": pair_id,
        "aliases": ";".join(aliases),
        "neighbor_group": parent_region,
    }


def build_semantic_map(labels_path: Path, output: Path, atlas_name: str = "schaefer100") -> List[Dict[str, Any]]:
    payload = read_json(labels_path)
    atlas_version = payload.get("atlas_name") or labels_path.parent.name
    labels = payload.get("labels") or []
    rows = []
    for idx, raw_label in enumerate(labels):
        if idx == 0 or str(raw_label).strip().lower() == "background":
            continue
        rows.append(_semantic_row(atlas_name, atlas_version, idx, str(raw_label)))
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def _row_by_canonical(rows: Iterable[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(row.get("canonical_label")): row for row in rows if row.get("canonical_label")}


def _gold_path(raw: str) -> Optional[Path]:
    if not raw:
        return None
    resolved = _existing_path(raw)
    if resolved:
        return Path(resolved)
    marker = "/benchmarks/gold/"
    if marker in raw:
        suffix = raw.split(marker, 1)[1]
        candidate = REPO_ROOT / "benchmarks" / "data" / "gold" / suffix
        if candidate.exists():
            return candidate
    candidate = REPO_ROOT / raw.replace("benchmarks/gold/", "benchmarks/data/gold/", 1)
    return candidate if candidate.exists() else None


def build_gold_jsonl(manifest: Path, semantic_rows: List[Dict[str, Any]], annotation_out: Path, lateralization_out: Path) -> None:
    sem = _row_by_canonical(semantic_rows)
    annotation_out.parent.mkdir(parents=True, exist_ok=True)
    lateralization_out.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open(newline="", encoding="utf-8") as f, annotation_out.open("w", encoding="utf-8") as ann_f, lateralization_out.open("w", encoding="utf-8") as li_f:
        for row in csv.DictReader(f):
            task = row.get("task_family")
            if task not in {"annotation", "lateralization"}:
                continue
            gp = _gold_path(row.get("resolved_gold_path") or row.get("gold_path") or "")
            if not gp:
                continue
            gold = json.loads(gp.read_text(encoding="utf-8"))
            gr = gold.get("gold_result", {}) or {}
            if task == "annotation":
                records = gr.get("accepted_annotation_records") or []
                exact = []
                seen_exact = set()
                for item in records:
                    label = str(item.get("canonical_label") or "").strip()
                    if label and label not in seen_exact:
                        exact.append(label)
                        seen_exact.add(label)
                accepted = []
                seen = set()
                for label in exact:
                    meta = sem.get(label, {})
                    candidates = [
                        {"label": label, "relevance": 3, "reason": "exact atlas parcel match"},
                        {"canonical_region": meta.get("canonical_region"), "relevance": 2, "reason": "same canonical anatomical region"},
                        {"canonical_region": meta.get("canonical_region"), "canonical_network": meta.get("canonical_network"), "relevance": 2, "reason": "same region and network"},
                        {"parent_region": meta.get("parent_region"), "relevance": 1, "reason": "same parent anatomical region"},
                    ]
                    for item in candidates:
                        key = json.dumps(item, sort_keys=True)
                        if key not in seen and any(v not in (None, "") for k, v in item.items() if k != "relevance"):
                            accepted.append(item)
                            seen.add(key)
                ann_f.write(json.dumps({"case_id": row["case_id"], "task_family": "annotation", "exact_labels": exact, "accepted_labels": accepted}, ensure_ascii=False) + "\n")
            else:
                pairs = gr.get("accepted_bilateral_pairs") or []
                exact_pair_ids = []
                accepted_pairs = []
                for pair in pairs:
                    left = sem.get(normalize_label(pair.get("left_roi_name") or pair.get("left") or "").get("canonical_label"), {})
                    right = sem.get(normalize_label(pair.get("right_roi_name") or pair.get("right") or "").get("canonical_label"), {})
                    pair_id = left.get("bilateral_pair_id") or right.get("bilateral_pair_id")
                    if not pair_id:
                        continue
                    exact_pair_ids.append(pair_id)
                    accepted_pairs.extend(
                        [
                            {"pair_id": pair_id, "relevance": 3, "reason": "exact intended bilateral pair"},
                            {"canonical_region": left.get("canonical_region"), "relevance": 2, "reason": "same canonical anatomical region"},
                            {"parent_region": left.get("parent_region"), "relevance": 1, "reason": "same parent anatomical region"},
                        ]
                    )
                ref = gr.get("reference_evidence", {}) or {}
                li_vals = [v for v in [ref.get("reference_a_li"), ref.get("reference_b_li")] if isinstance(v, (int, float))]
                gold_li = sum(li_vals) / len(li_vals) if li_vals else None
                li_f.write(
                    json.dumps(
                        {
                            "case_id": row["case_id"],
                            "task_family": "lateralization",
                            "target_region_query": row.get("query"),
                            "exact_pair_ids": exact_pair_ids,
                            "accepted_pairs": accepted_pairs,
                            "gold_li": gold_li,
                            "gold_classification": (gr.get("accepted_classifications") or [""])[0],
                            "classification_threshold": 0.20,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default="benchmarks/data/manifests/data500.csv")
    parser.add_argument("--labels", default="benchmarks/data/assets/atlases/schaefer_2018/schaefer_100_7net_2mm/labels.json")
    parser.add_argument("--semantic-map", default="benchmarks/metadata/atlas_semantic_label_map.csv")
    parser.add_argument("--annotation-gold", default="benchmarks/data/gold/annotation_gold_semantic_v2.jsonl")
    parser.add_argument("--lateralization-gold", default="benchmarks/data/gold/lateralization_gold_semantic_v2.jsonl")
    args = parser.parse_args()
    rows = build_semantic_map(Path(args.labels), Path(args.semantic_map))
    build_gold_jsonl(Path(args.manifest), rows, Path(args.annotation_gold), Path(args.lateralization_gold))
    print(args.semantic_map)
    print(args.annotation_gold)
    print(args.lateralization_gold)


if __name__ == "__main__":
    main()
