#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
根据 gold 标注 + 本地模型，生成 eval_samples.jsonl，
供 eval_semantic.py 使用。

用法：
    (neuro) python generate_eval_samples_from_local.py eval_gold.jsonl eval_samples.jsonl
"""

import json
import sys
import asyncio
from typing import Dict, Any

from app.eval.semantic_eval_utils import extract_intent_ops, summarize_plan_ops_rule_based
from app.agents.planner import get_plan_json  # 你刚才加的 wrapper，按实际路径改


async def process_sample(gold_item: Dict[str, Any]) -> Dict[str, Any]:
    sid = gold_item["id"]
    query = gold_item["query"]
    gold_ops = gold_item.get("gold_required_ops", [])

    # 1) Intent 抽取
    intent_res = await extract_intent_ops(query)
    intent_required_ops = intent_res["required_ops"]

    # 2) 构造一个简易 inspection_report（评估阶段不需要真实文件）
    inspection_report = {
        "has_file": False,
        "path": None,
        "recommendation": "branch_static_map",
    }

    # 3) Planner 生成 pipeline JSON
    plan_json = await get_plan_json(query, inspection_report)

    # 4) 规则 Summarizer 抽出 realized_ops
    plan_sem = summarize_plan_ops_rule_based(plan_json)
    plan_realized_ops = plan_sem["realized_ops"]

    # 5) 返回一条 eval_samples 记录
    return {
        "id": sid,
        "query": query,
        "gold_required_ops": gold_ops,
        "intent_required_ops": intent_required_ops,
        "plan_realized_ops": plan_realized_ops,
        # 方便 debug：顺便把 plan_json 存进去
        "plan_json": plan_json,
    }


async def main(input_path: str, output_path: str):
    gold_items = []
    with open(input_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            gold_items.append(json.loads(line))

    print(f"Loaded {len(gold_items)} gold samples from {input_path}")

    results = []
    for item in gold_items:
        sid = item["id"]
        print(f"Processing sample {sid} ...")
        try:
            res = await process_sample(item)
            results.append(res)
        except Exception as e:
            print(f"❌ Error processing {sid}: {repr(e)}")

    with open(output_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Saved {len(results)} eval samples to {output_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("用法: python generate_eval_samples_from_local.py eval_gold.jsonl eval_samples.jsonl")
        sys.exit(1)
    in_path = sys.argv[1]
    out_path = sys.argv[2]
    asyncio.run(main(in_path, out_path))
