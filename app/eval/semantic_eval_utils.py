# app/eval/semantic_eval_utils.py

import json
from typing import Dict, Any, List
from app.config import client, PLANNER_MODEL_NAME  # 用你本地 Qwen Planner LoRA

INTENT_MODEL = PLANNER_MODEL_NAME

SEMANTIC_OPS = [
    "inspect_data",
    "normalize_to_template",
    "atlas_parcellation",
    "hemisphere_lateralization_index",
    "focus_roi_hippocampus",
    "auto_annotation",
    "report",
]

INTENT_SYSTEM_PROMPT = f"""你是一个脑科学分析任务的语义解析器。

你的任务：根据用户的自然语言需求，从中抽取出“必须完成的高层语义操作”。

只允许使用以下语义操作名（字符串），不要发明新的：
{json.dumps(SEMANTIC_OPS, ensure_ascii=False, indent=2)}

说明：
- "normalize_to_template": 需要把脑图标准化到 MNI 空间，对应 preprocess_standardize_space。
- "atlas_parcellation": 需要做脑区分区 / 提取 ROI，对应 parcellate_and_extract。
- "hemisphere_lateralization_index": 需要计算左右半球的侧化指数，对应 calculate_lateralization。
- "focus_roi_hippocampus": 说明用户特别关心海马体，需要对海马体单独分析。
- "auto_annotation": 需要对静态图做自动图谱匹配与注释，对应 auto_annotate_static_map。
- "report": 需要生成结果报告，对应 generate_report。
- "inspect_data": 只是数据检查，通常不标为用户“必须需求”，除非用户明确提出。

输出格式：严格 JSON，对象：
{{
  "required_ops": [...],
  "optional_ops": [...]
}}
"""

INTENT_USER_PROMPT_TEMPLATE = """用户需求：
{query}

请你根据上述定义，从中抽取 required_ops（必须做）和 optional_ops（可以做但不是必须）。
只输出 JSON 对象，不要任何解释。
"""


async def extract_intent_ops(query: str) -> Dict[str, Any]:
    user_prompt = INTENT_USER_PROMPT_TEMPLATE.format(query=query)

    resp = await client.chat.completions.create(
        model=INTENT_MODEL,
        messages=[
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,
        max_tokens=512,
        response_format={"type": "json_object"},
    )

    content = resp.choices[0].message.content
    data = json.loads(content)

    def _clean_ops(x) -> List[str]:
        if not isinstance(x, list):
            return []
        # 只保留在 SEMANTIC_OPS 列表里的项
        return sorted(list({op for op in x if op in SEMANTIC_OPS}))

    required_ops = _clean_ops(data.get("required_ops"))
    optional_ops = _clean_ops(data.get("optional_ops"))

    return {
        "required_ops": required_ops,
        "optional_ops": optional_ops,
    }


# 继续写在 app/eval/semantic_eval_utils.py 里

from typing import Set

def summarize_plan_ops_rule_based(plan_json: Dict[str, Any]) -> Dict[str, Any]:
    """
    规则版 Plan Summarizer：
    根据 pipeline 中每个 step 的 action / parameters，推断实现了哪些 semantic ops。
    只依赖你在 PLANNER_SYSTEM_PROMPT 里定义的工具名。
    """
    realized: Set[str] = set()

    pipeline = plan_json.get("pipeline") or []
    if not isinstance(pipeline, list):
        pipeline = []

    for step in pipeline:
        if not isinstance(step, dict):
            continue
        action = (step.get("action") or "").strip()
        params = step.get("parameters") or {}

        # 1) inspect
        if action == "inspect_data":
            realized.add("inspect_data")

        # 2) 归一化
        if action == "preprocess_standardize_space":
            realized.add("normalize_to_template")

        # 3) 分区/ROI 提取
        if action == "parcellate_and_extract":
            realized.add("atlas_parcellation")

        # 4) 自动注释
        if action == "auto_annotate_static_map":
            realized.add("auto_annotation")

        # 5) 报告
        if action == "generate_report":
            realized.add("report")

        # 6) 侧化 + 海马体特异
        if action == "calculate_lateralization":
            realized.add("hemisphere_lateralization_index")
            # 从多种参数名里找 roi_name
            roi_name = (
                params.get("roi_name")
                or params.get("roi")
                or params.get("target_roi")
            )
            if isinstance(roi_name, str):
                if "hippo" in roi_name.lower() or "海马" in roi_name:
                    realized.add("focus_roi_hippocampus")

    # 最终只保留定义过的 op
    realized_ops = sorted(list({op for op in realized if op in SEMANTIC_OPS}))

    return {"realized_ops": realized_ops}
