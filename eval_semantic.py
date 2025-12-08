#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
最小可用版：语义缺失评估脚本

用法：
    python eval_semantic.py eval_samples.jsonl
"""

import json
import sys
from dataclasses import dataclass
from typing import List, Set, Dict, Optional
from collections import Counter, defaultdict


@dataclass
class Sample:
    sid: str
    query: str
    gold_required_ops: Set[str]
    intent_required_ops: Set[str]
    plan_realized_ops: Set[str]


@dataclass
class SampleEvalResult:
    sample: Sample
    recall_intent: float
    recall_plan: float
    error_type: str   # "ok" / "semantic_understanding" / "planning_mapping"
    missing_in_intent: Set[str]
    missing_in_plan: Set[str]


def load_samples(path: str) -> List[Sample]:
    samples: List[Sample] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)

            sid = data["id"]
            query = data.get("query", "")

            gold = set(data.get("gold_required_ops", []))
            intent = set(data.get("intent_required_ops", []))
            plan = set(data.get("plan_realized_ops", []))

            samples.append(Sample(
                sid=sid,
                query=query,
                gold_required_ops=gold,
                intent_required_ops=intent,
                plan_realized_ops=plan,
            ))
    return samples


def eval_sample(sample: Sample) -> SampleEvalResult:
    R = sample.gold_required_ops
    A = sample.intent_required_ops
    P = sample.plan_realized_ops

    if not R:
        # 没有 gold 标注的样本，直接跳过或标记
        return SampleEvalResult(
            sample=sample,
            recall_intent=1.0,
            recall_plan=1.0,
            error_type="no_gold",
            missing_in_intent=set(),
            missing_in_plan=set(),
        )

    recall_intent = len(R & A) / len(R)
    recall_plan = len(R & P) / len(R)

    missing_in_intent = R - A
    missing_in_plan = R - P

    if missing_in_intent:
        error_type = "semantic_understanding"
    elif missing_in_plan:
        error_type = "planning_mapping"
    else:
        error_type = "ok"

    return SampleEvalResult(
        sample=sample,
        recall_intent=recall_intent,
        recall_plan=recall_plan,
        error_type=error_type,
        missing_in_intent=missing_in_intent,
        missing_in_plan=missing_in_plan,
    )


def aggregate_results(results: List[SampleEvalResult]) -> None:
    # 过滤掉没有 gold 的样本
    results = [r for r in results if r.error_type != "no_gold"]
    if not results:
        print("没有有效样本（缺少 gold_required_ops）。")
        return

    n = len(results)
    avg_recall_intent = sum(r.recall_intent for r in results) / n
    avg_recall_plan = sum(r.recall_plan for r in results) / n

    error_counter = Counter(r.error_type for r in results)

    # 每个 op 的召回情况（按 gold 统计）
    op_gold_count = Counter()
    op_intent_hit = Counter()
    op_plan_hit = Counter()

    for r in results:
        R = r.sample.gold_required_ops
        A = r.sample.intent_required_ops
        P = r.sample.plan_realized_ops
        for op in R:
            op_gold_count[op] += 1
            if op in A:
                op_intent_hit[op] += 1
            if op in P:
                op_plan_hit[op] += 1

    print("=== Overall Metrics ===")
    print(f"#samples: {n}")
    print(f"avg_recall_intent: {avg_recall_intent:.3f}")
    print(f"avg_recall_plan  : {avg_recall_plan:.3f}")
    print()

    print("=== Error Type Distribution ===")
    for etype, cnt in error_counter.items():
        print(f"{etype:24s}: {cnt:4d} ({cnt / n:.1%})")
    print()

    print("=== Per-Op Recall (only ops with >= 3 gold occurrences) ===")
    for op, total in op_gold_count.items():
        if total < 3:
            continue
        ri = op_intent_hit[op] / total
        rp = op_plan_hit[op] / total
        print(f"{op:40s} | gold={total:3d} | intent_recall={ri:5.2f} | plan_recall={rp:5.2f}")
    print()

    # 打印几个典型错误案例（可选）
    print("=== Example Errors (up to 5 for each type) ===")
    by_type: Dict[str, List[SampleEvalResult]] = defaultdict(list)
    for r in results:
        by_type[r.error_type].append(r)

    for etype in ["semantic_understanding", "planning_mapping"]:
        examples = by_type.get(etype, [])[:5]
        if not examples:
            continue
        print(f"\n-- {etype} --")
        for r in examples:
            s = r.sample
            print(f"[id={s.sid}] query={s.query}")
            print(f"  gold   : {sorted(list(s.gold_required_ops))}")
            print(f"  intent : {sorted(list(s.intent_required_ops))}")
            print(f"  plan   : {sorted(list(s.plan_realized_ops))}")
            print(f"  missing_in_intent: {sorted(list(r.missing_in_intent))}")
            print(f"  missing_in_plan  : {sorted(list(r.missing_in_plan))}")
            print()


def main():
    if len(sys.argv) != 2:
        print("用法: python eval_semantic.py eval_samples.jsonl")
        sys.exit(1)

    path = sys.argv[1]
    samples = load_samples(path)
    if not samples:
        print(f"文件 {path} 中没有样本。")
        sys.exit(1)

    results = [eval_sample(s) for s in samples]
    aggregate_results(results)


if __name__ == "__main__":
    main()
