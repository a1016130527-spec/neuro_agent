# -*- coding: utf-8 -*-
"""
测试本地 Qwen-30B 是否具备：
1）把神经影像任务拆成自然语言步骤的能力
2）在给定自然语言步骤 + toolbox_schema 的情况下，映射到工具名的能力

用法：
    python test_two_stage_qwen30b.py
"""

import asyncio
import json
import re
from dataclasses import dataclass, asdict
from typing import List, Dict

from openai import AsyncOpenAI


# ======== 根据你的本地配置自行调整 =========
VLLM_API_URL = "http://localhost:8001/v1"
VLLM_API_KEY = "EMPTY"
MODEL_NAME = "Qwen3-30B-A3B-Instruct-2507-Planner"

client = AsyncOpenAI(api_key=VLLM_API_KEY, base_url=VLLM_API_URL)

# 和你 planner 里类似的 toolbox schema（简化版）
TOOLBOX_SCHEMA: Dict[str, Dict] = {
    "inspect_data": {
        "description": "检查输入文件类型和形状，返回 inspection_report。",
        "required_params": ["file_path"],
    },
    "preprocess_standardize_space": {
        "description": "将 NIfTI 图像标准化到 MNI 空间。",
        "required_params": ["source_file"],
    },
    "parcellate_and_extract": {
        "description": "根据 atlas 对脑图进行 parcellation，并导出 ROI 数据 JSON。",
        "required_params": ["source_file", "atlas_name", "output_path"],
    },
    "calculate_lateralization": {
        "description": "根据 ROI JSON 计算侧化指数。",
        "required_params": ["source_file", "roi_name"],
    },
    "auto_annotate_static_map": {
        "description": "对静态脑图进行自动图谱注释（top-k ROI）。",
        "required_params": ["source_file"],
    },
    "load_connectivity_matrix": {
        "description": "加载已有连接矩阵（npy/csv/nifti）。",
        "required_params": ["file"],
    },
    "threshold_matrix": {
        "description": "对连接矩阵做阈值处理。",
        "required_params": ["matrix"],
    },
    "compute_graph_metrics": {
        "description": "计算图论指标（small-worldness 等）。",
        "required_params": ["matrix"],
    },
}

# ======== Step1 & Step2 用的 system prompt ========

STEP1_SYSTEM_PROMPT = r"""
你是一个神经影像分析任务的「步骤拆解助手」。

你的职责只有一件事：
在【不考虑具体工具名字、不提函数名】的前提下，
用自然语言列出完成该任务需要的关键子步骤。

要求：
- 用有序列表或者分行句子给出步骤（1. 2. 3. 或者 每行一个步骤）
- 每个步骤尽量具体，比如：
  - 检查输入脑图数据是否为 3D/4D NIfTI
  - 将脑图标准化到标准空间（如 MNI 模板）
  - 根据指定脑区图谱进行分割，得到各 ROI 的数值
  - 从结果中找到左右海马体，并计算侧化指数
- 不要出现任何工具/函数的名字（例如 inspect_data、parcellate_and_extract 等）
- 不要输出 JSON，只要自然语言步骤列表
"""

STEP2_SYSTEM_PROMPT = r"""
你是一个「工具映射助手」。

你收到的输入有：
1）用户需求
2）你（或其他模块）写出的自然语言子步骤列表
3）一个 toolbox_schema（列出了可用的工具名及其描述）

你的职责：
- 根据这些自然语言步骤 + toolbox_schema 的描述，
  判断应该使用哪些工具（tool name）。
- 输出一个 JSON 对象，格式严格如下：

{
  "tools": ["tool_name_1", "tool_name_2", "..."]
}

要求：
- tools 数组中只包含 toolbox_schema 里存在的工具名
- 可以根据需要排序，但一般建议按执行顺序排序
- 不要输出其他字段，不要加解释
"""

# ======== 测试样例定义 ========

@dataclass
class TestCase:
    name: str
    query: str
    expected_step_keywords: List[str]
    expected_tools: List[str]


TEST_CASES: List[TestCase] = [
    TestCase(
        name="静态脑图：海马体侧化指数",
        query="根据这个静态脑图，计算左右海马体的侧化指数",
        expected_step_keywords=["检查", "标准化", "模板", "分割", "侧化"],
        expected_tools=[
            "inspect_data",
            "preprocess_standardize_space",
            "parcellate_and_extract",
            "calculate_lateralization",
        ],
    ),
    TestCase(
        name="已有矩阵：计算图论小世界指标",
        query="这是一个功能连接矩阵，帮我计算一下小世界性指标",
        expected_step_keywords=["检查", "加载", "阈值", "图论", "指标"],
        expected_tools=[
            "inspect_data",
            "load_connectivity_matrix",
            "threshold_matrix",
            "compute_graph_metrics",
        ],
    ),
]


# ======== 工具函数 ========

def simple_recall_from_text(text: str, keywords: List[str]) -> float:
    """
    粗糙地看一下自然语言步骤里面有多少关键词命中。
    """
    text = text or ""
    hit = 0
    for kw in keywords:
        if kw in text:
            hit += 1
    return hit / max(len(keywords), 1)


def extract_tools_from_json_like(text: str) -> List[str]:
    """
    尝试从模型输出中解析 {"tools": [...]} 结构。
    - 优先 json.loads
    - 失败时用简单正则兜底
    """
    text = text.strip()
    # 1. 直接 JSON
    try:
        obj = json.loads(text)
        tools = obj.get("tools") if isinstance(obj, dict) else None
        if isinstance(tools, list):
            return [str(t) for t in tools]
    except Exception:
        pass

    # 2. 正则从中间抽 ["a","b"]
    #   不保证特别鲁棒，但足够看到模型有没有大致说对
    m = re.search(r"\[([^\]]+)\]", text, re.S)
    if not m:
        return []
    inside = m.group(1)
    # 切逗号，去空格和引号
    raw_items = [x.strip() for x in inside.split(",")]
    cleaned = []
    for it in raw_items:
        it = it.strip().strip('"').strip("'")
        if it:
            cleaned.append(it)
    return cleaned


async def call_step1(query: str) -> str:
    """
    执行「步骤拆解」阶段的模型调用。
    """
    user_prompt = (
        f"用户需求：\n{query}\n\n"
        "请列出完成该任务所需的关键子步骤（只用自然语言，不要出现工具名）。"
    )
    resp = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": STEP1_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        max_tokens=1024,
    )
    return resp.choices[0].message.content or ""


async def call_step2(query: str, nl_steps: str) -> str:
    """
    执行「自然语言步骤 -> 工具名」阶段的模型调用。
    """
    toolbox_json = json.dumps(TOOLBOX_SCHEMA, ensure_ascii=False, indent=2)
    user_prompt = f"""
用户原始需求：
{query}

这是上一个阶段写出的自然语言步骤列表：
{nl_steps}

下面是可用工具的 toolbox_schema：
{toolbox_json}

请你根据这些步骤和工具描述，输出一个 JSON：
{{
  "tools": ["tool_name_1", "tool_name_2", "..."]
}}

只输出 JSON 对象本身，不要加解释。
""".strip()

    resp = await client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": STEP2_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        max_tokens=512,
        response_format={"type": "json_object"},  # 尝试约束为 JSON
    )
    return resp.choices[0].message.content or ""


def tool_recall(pred_tools: List[str], expected_tools: List[str]) -> float:
    """
    计算工具名的 recall：|pred ∩ gold| / |gold|
    """
    if not expected_tools:
        return 1.0
    s_pred = set(pred_tools)
    s_gold = set(expected_tools)
    inter = len(s_pred & s_gold)
    return inter / len(s_gold)


async def run_one_case(case: TestCase):
    print("=" * 80)
    print(f"Test case: {case.name}")
    print(f"Query    : {case.query}")
    print("-" * 80)

    # ===== Step1 =====
    print("[Step1] 拆解自然语言步骤 …")
    nl_steps = await call_step1(case.query)
    print("Step1 output:\n", nl_steps)
    step_recall = simple_recall_from_text(nl_steps, case.expected_step_keywords)
    print(f"Step1 keyword recall: {step_recall:.2f} (基于关键词 {case.expected_step_keywords})")

    # ===== Step2 =====
    print("\n[Step2] 从步骤 + toolbox 映射工具名 …")
    raw_tools_json = await call_step2(case.query, nl_steps)
    print("Step2 raw JSON:\n", raw_tools_json)
    pred_tools = extract_tools_from_json_like(raw_tools_json)
    print("Step2 parsed tools:", pred_tools)
    tool_rec = tool_recall(pred_tools, case.expected_tools)
    print(f"Step2 tool recall : {tool_rec:.2f} (gold={case.expected_tools})")

    print("\nSummary:")
    print(json.dumps({
        "case": case.name,
        "step1_keyword_recall": step_recall,
        "step2_tool_recall": tool_rec,
        "pred_tools": pred_tools,
    }, ensure_ascii=False, indent=2))


async def main():
    for case in TEST_CASES:
        await run_one_case(case)


if __name__ == "__main__":
    asyncio.run(main())
