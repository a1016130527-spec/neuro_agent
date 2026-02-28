# app/agents/intent.py (比如新建这么个文件)
TASK_FAMILIES = [
    "static_lateralization",
    "matrix_small_world",
    "static_annotation",
    "static_region_enrichment",
    "static_gene_enrichment",
    "matrix_fc_enrichment",
    "static_gene_expression_map",
    "static_gene_expression_decoding",
    "receptor_gene_colocalization",
    "unknown",
    "static_small_world",
]

FAMILY_SLOT_SPECS = {
    "static_lateralization": {
        "roi_name": {
            "type": "string",
            "required": True,
            "desc": "主要感兴趣的脑区名，比如 'Hippocampus' 或 '海马体'",
        },
        "also_do_annotation": {
            "type": "boolean",
            "required": False,
            "default": False,
            "desc": "是否同时做一次自动图谱匹配与注释",
        },
        "atlas_name": {
            "type": "string",
            "required": False,
            "default": "aal",
            "desc": "如果用户点名了图谱就用用户的，否则默认 aal",
        },
    },
    "matrix_small_world": {
        "matrix_kind": {
            "type": "string",
            "required": False,
            "default": "functional",
            "desc": "功能/结构，可以从 query 里推",
        },
        "threshold": {
            "type": "number",
            "required": False,
            "default": 0.2,
            "desc": "如果用户提到阈值就用用户的，否则用默认",
        },
    },
    "static_annotation": {
        "atlas_name": {
            "type": "string",
            "required": False,
            "default": "aal",
            "desc": "自动图谱匹配用的图谱",
        },
        "threshold": {
            "type": "number",
            "required": False,
            "default": 0.01,
        },
        "top_k": {
            "type": "integer",
            "required": False,
            "default": 10,
        },
    },
    "static_small_world": {
        "atlas_name": {
            "type": "string",
            "required": False,
            "default": "aal",
            "desc": "静态小世界分析时使用的图谱（AAL/Schaefer 等）",
        },
        "threshold": {
            "type": "number",
            "required": False,
            "default": 0.2,
            "desc": "构图后做二值/稀疏化时使用的连接阈值",
        },
    },
    "static_region_enrichment": {
        "region_mode": {
            "type": "string",
            "required": False,
            "default": "by_label",
            "desc": "区域处理方式：by_label（每个 label 单独）或 all_nonzero（全非零合并）",
        },
        "top_k_terms": {
            "type": "integer",
            "required": False,
            "default": 20,
            "desc": "每个区域返回的最显著功能词条数量",
        },
        "permubot": {
            "type": "boolean",
            "required": False,
            "default": False,
            "desc": "是否执行置换检验",
        },
        "permu_mode": {
            "type": "string",
            "required": False,
            "default": "random",
            "desc": "置换方式：random（随机）或 contiguous（连续块）或 clusters（簇级）",
        },
        "permu_times": {
            "type": "integer",
            "required": False,
            "default": 100,
            "desc": "置换次数",
        },
    },
    "static_gene_enrichment": {
        "region_mode": {
            "type": "string",
            "required": False,
            "default": "by_label",
            "desc": "区域处理方式：by_label（每个 label 单独）或 all_nonzero（全非零合并）",
        },
        "roi_size": {
            "type": "integer",
            "required": False,
            "default": 6,
            "desc": "Allen ROI 球的尺寸（3/6/9mm）",
        },
        "sample_thres": {
            "type": "integer",
            "required": False,
            "default": 5,
            "desc": "至少多少 ROIs 映射到该区域才纳入分析",
        },
        "top_k_genes": {
            "type": "integer",
            "required": False,
            "default": 50,
            "desc": "每个区域输出的基因数量",
        },
        "permubot": {
            "type": "boolean",
            "required": False,
            "default": False,
            "desc": "是否执行置换检验",
        },
        "permu_mode": {
            "type": "string",
            "required": False,
            "default": "exclude_self",
            "desc": "置换方式：exclude_self 或 include_self",
        },
        "permu_times": {
            "type": "integer",
            "required": False,
            "default": 100,
            "desc": "置换次数",
        },
    },
    "matrix_fc_enrichment": {
        "act_perc": {
            "type": "number",
            "required": False,
            "default": 0.0,
            "desc": "FC 富集时，区域激活比例的阈值",
        },
        "fc_threshold": {
            "type": "number",
            "required": False,
            "default": 0.0,
            "desc": "从矩阵提取 FC 时的阈值（绝对值）",
        },
        "top_k_terms": {
            "type": "integer",
            "required": False,
            "default": 20,
            "desc": "返回的功能词条数量",
        },
        "permubot": {
            "type": "boolean",
            "required": False,
            "default": False,
            "desc": "是否执行置换检验",
        },
        "permu_times": {
            "type": "integer",
            "required": False,
            "default": 100,
            "desc": "置换次数",
        },
    },
    "static_gene_expression_map": {
        "gene_names": {
            "type": "string",
            "required": True,
            "desc": "基因名称列表（用空格或逗号分隔）",
        },
        "roi_size": {
            "type": "integer",
            "required": False,
            "default": 6,
            "desc": "Allen ROI 球的尺寸（3/6/9mm）",
        },
        "smooth_sigma": {
            "type": "number",
            "required": False,
            "default": 1.5,
            "desc": "平滑核大小（sigma）",
        },
    },
    "static_gene_expression_decoding": {
        "roi_size": {
            "type": "integer",
            "required": False,
            "default": 6,
            "desc": "Allen ROI 球的尺寸（3/6/9mm）",
        },
        "method": {
            "type": "string",
            "required": False,
            "default": "spearman",
            "desc": "相关性方法（pearson / spearman）",
        },
        "top_k_genes": {
            "type": "integer",
            "required": False,
            "default": 50,
            "desc": "返回最相似的前 N 个基因",
        },
    },
    "receptor_gene_colocalization": {
        "receptor_map_path": {
            "type": "string",
            "required": False,
            "desc": "可选：受体密度图文件路径",
        },
        "receptor_name": {
            "type": "string",
            "required": False,
            "desc": "受体名称或别名（来自 receptors.yaml）",
        },
        "receptor_space": {
            "type": "string",
            "required": False,
            "default": "MNI152",
            "desc": "受体图的目标空间（MNI152 / fsaverage / fsLR 等）",
        },
        "neuromaps_cache_dir": {
            "type": "string",
            "required": False,
            "desc": "本地 neuromaps 数据缓存目录",
        },
        "gene_names": {
            "type": "string",
            "required": True,
            "desc": "基因名称列表（用空格或逗号分隔）",
        },
        "gene_map_path": {
            "type": "string",
            "required": False,
            "desc": "可选：预先准备好的基因表达图（与受体图同空间）",
        },
        "roi_size": {
            "type": "integer",
            "required": False,
            "default": 6,
            "desc": "Allen ROI 球的尺寸（3/6/9mm）",
        },
        "smooth_sigma": {
            "type": "number",
            "required": False,
            "default": 1.5,
            "desc": "平滑核大小（sigma）",
        },
        "method": {
            "type": "string",
            "required": False,
            "default": "spearman",
            "desc": "相关性方法（pearson / spearman）",
        },
        "null_method": {
            "type": "string",
            "required": False,
            "default": "shuffle",
            "desc": "置换方式（shuffle / none）",
        },
        "permu_times": {
            "type": "integer",
            "required": False,
            "default": 1000,
            "desc": "置换次数",
        },
    },
}


# app/agents/intent.py

import json
from typing import Tuple, Dict, Any
from app.config import client, PLANNER_MODEL_NAME
#from .slot_specs import TASK_FAMILIES, FAMILY_SLOT_SPECS  # 你可以按前面的定义拆个文件

INTENT_MODEL_NAME = PLANNER_MODEL_NAME  # 先复用一个模型，以后可以换小模型


def _build_family_hint() -> str:
    """把每个 family 的含义 + slots schema 变成一段 prompt 让模型看懂。"""
    lines = []
    lines.append("当前支持的任务家族 (task_family) 如下：")
    lines.append("1) static_lateralization: 静态脑图，计算左右某个脑区的侧化指数，例如“左右海马体的侧化”。")
    lines.append("2) matrix_small_world: 已有功能/结构连接矩阵，计算图论小世界属性。")
    lines.append("3) static_annotation: 静态脑图，做自动图谱匹配与脑区注释（top-k 激活脑区）。")
    lines.append("4) static_small_world: 静态脑图（如 t 图/激活图/形态图），先做图谱分割→根据 ROI 数值构造形态学相似性网络→计算小世界指标。")
    lines.append("5) static_region_enrichment: 静态脑图/簇图，做区域功能富集分析（类似 BAT 的区域富集）。")
    lines.append("6) static_gene_enrichment: 静态脑图/簇图，做区域基因富集分析（Allen Brain 数据）。")
    lines.append("7) matrix_fc_enrichment: 连接矩阵/FC 列表，做功能连接富集分析（BAT FC 功能富集）。")
    lines.append("8) static_gene_expression_map: 静态基因表达可视化（基于 Allen ROI，生成连续表达图）。")
    lines.append("9) static_gene_expression_decoding: 输入一张静态脑图，与每个基因的表达模式做空间相关，输出最相似基因。")
    lines.append("10) receptor_gene_colocalization: 受体密度图与基因表达图做空间共定位（相关性/置换）。")
    lines.append("11) unknown: 以上都不符合时使用。")
    lines.append("\n每个 family 需要的 slots 如下：")

    for fam, spec in FAMILY_SLOT_SPECS.items():
        lines.append(f"- {fam}:")
        for name, meta in spec.items():
            req = "必填" if meta.get("required") else "可选"
            default = f"，默认值={meta.get('default')}" if "default" in meta else ""
            desc = meta.get("desc") or ""
            lines.append(f"    - {name} ({req}{default}): {desc}")
    return "\n".join(lines)


INTENT_SYSTEM_PROMPT = """
你是一个脑科学任务意图分类 + 参数抽取器。

目标：
1. 根据用户 query 和数据检查结果 (inspection_report)，判断属于哪个 task_family。
2. 从用户 query 中抽取各个 family 对应的参数 (slots)，构造 JSON 对象。
3. 如果用户没提到某个可选参数，用 null 表示；不要自己瞎编。
4. 对于“unknown” family，只需要给出 task_family="unknown"，slots 给一个空对象 {} 即可。

输出格式：
你必须只输出一个 JSON 对象，形如：
{
  "task_family": "static_lateralization",
  "slots": {
    "roi_name": "Hippocampus",
    "also_do_annotation": false,
    "atlas_name": "aal"
  },
  "debug": {
    "reason": "为什么判断成这个 family 的自然语言说明",
    "nl_steps": [
      "用自然语言列出实现步骤1",
      "实现步骤2"
    ]
  }
}
""".strip() + "\n\n" + _build_family_hint()

# 每个 slot 的“人类可读含义”，用在二次验证 prompt 里
SLOT_DISPLAY_NAMES: Dict[str, str] = {
    "roi_name": "脑图的 ROI 目标脑区（例如：海马体、杏仁核等）",
    "atlas_name": "使用的脑区图谱名称（例如：AAL、Schaefer 等）",
    "threshold": "做统计/激活判断时使用的阈值（例如：2.3 或 p<0.05 对应的 Z/T）",
    "top_k": "在结果中只保留前 N 个最显著的脑区（top-N 个 ROI 的个数）",
    "region_mode": "区域处理方式（by_label / all_nonzero）",
    "top_k_terms": "每个区域返回的最显著功能词条数量",
    "permubot": "是否执行置换检验",
    "permu_mode": "置换方式（random / contiguous / clusters 或 exclude_self / include_self）",
    "permu_times": "置换次数",
    "roi_size": "Allen ROI 球的尺寸（3/6/9mm）",
    "sample_thres": "至少多少 ROIs 映射到该区域才纳入分析",
    "top_k_genes": "返回的基因数量（top-N）",
    "act_perc": "FC 富集时，区域激活比例阈值",
    "fc_threshold": "从矩阵提取 FC 时的阈值（绝对值）",
    "gene_names": "基因名称列表（用空格或逗号分隔）",
    "smooth_sigma": "平滑核大小（sigma）",
    "gene_map_path": "预先准备好的基因表达图路径（与受体图同空间）",
    "method": "相关性方法（pearson / spearman）",
    "null_method": "置换方式（shuffle / none）",
    "receptor_name": "受体名称或别名（来自 receptors.yaml）",
    "receptor_map_path": "受体密度图文件路径",
    "receptor_space": "受体图空间（MNI152 / fsaverage / fsLR 等）",
    "neuromaps_cache_dir": "本地 neuromaps 数据缓存目录",
    # 以后要支持别的 family，就在这里继续补
}


async def verify_slots_from_query_with_llm(
    query: str,
    raw_slots: Dict[str, Any],
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """
    第二次 LLM 调用：只做一件事——
    对每个 slot 判断：这个值是不是用户在 query 里【明确说过】的？

    返回:
      cleaned_slots: {slot_key: value_or_None}  # 没在 query 明说的会被置为 None
      debug_info   : {slot_key: {value, mentioned, reason, display_name}}
    """
    # 没有 slot，直接返回
    if not raw_slots:
        return {}, {}

    # 构造带中文含义的 slot 描述，发给 LLM
    slots_for_prompt: Dict[str, Any] = {}
    for key, value in raw_slots.items():
        if value in (None, ""):
            continue
        display = SLOT_DISPLAY_NAMES.get(key, key)
        slots_for_prompt[key] = {
            "value": value,
            "display_name": display,
        }

    if not slots_for_prompt:
        return {}, {}

    system_prompt = (
        "你是一个严格的审查者，任务是：\n"
        "【仅根据用户原始 query 的中文内容】，判断每个候选槽位值是不是用户真的说过。\n\n"
        "重要规则：\n"
        "1. 你只能依赖 query 里的文字或非常直接的同义表述（例如“海马体”=“Hippocampus”），\n"
        "   不能因为这是常见默认值就当作用户说过。\n"
        "2. 如果 query 没有明显说明，就把该槽位记为 mentioned=false。\n"
        "3. 不要因为“这样做比较合理”就判定为 true，我们只关心“用户是否说过”。\n"
        "4. 输出一个 JSON 对象，格式严格如下：\n"
        "{\n"
        '  \"slots\": {\n'
        '    \"slot_key\": {\n'
        '      \"value\": <原值>,\n'
        '      \"mentioned\": true/false,\n'
        '      \"reason\": \"一句中文解释你为什么这么判断\",\n'
        '      \"display_name\": \"该槽位的人类含义（原样返回即可)\"\n'
        "    },\n"
        "    ...\n"
        "  }\n"
        "}\n"
        "不要在 JSON 外输出任何多余文本。"
    )

    user_prompt = (
        "用户原始 query 如下：\n"
        "----------------------\n"
        f"{query}\n"
        "----------------------\n\n"
        "下面是候选的槽位及其含义：\n"
        f"{json.dumps(slots_for_prompt, ensure_ascii=False, indent=2)}\n\n"
        "请逐个判断：在这个 query 中，用户是否明确说明了这些槽位的值？\n"
        "如果没有，就把该槽位的 mentioned 设为 false。"
    )

    resp = await client.chat.completions.create(
        model=SLOT_VERIFY_MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        max_tokens=512,
        response_format={"type": "json_object"},
    )

    content = resp.choices[0].message.content
    data = json.loads(content)

    slots_result = data.get("slots", {}) if isinstance(data, dict) else {}

    cleaned_slots: Dict[str, Any] = {}
    debug_info: Dict[str, Any] = {}

    for key, info in slots_result.items():
        if not isinstance(info, dict):
            continue
        value = info.get("value")
        mentioned = bool(info.get("mentioned"))
        cleaned_slots[key] = value if mentioned else None
        debug_info[key] = {
            "value": value,
            "mentioned": mentioned,
            "reason": info.get("reason"),
            "display_name": info.get("display_name", SLOT_DISPLAY_NAMES.get(key, key)),
        }

    return cleaned_slots, debug_info

async def classify_task_family_and_slots(
    query: str,
    inspection_report: Dict[str, Any],
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """
    返回: task_family, slots, debug_info
    - task_family: str, 如 'static_lateralization' / 'matrix_small_world' / 'static_annotation' / 'unknown'
    - slots: dict, 按 FAMILY_SLOT_SPECS 里定义的字段
    - debug_info: dict, 包含 reason / nl_steps / verify_slots 等
    """
    user_prompt = f"""
    User Query:
    {query}

    Inspection Report (JSON):
    {json.dumps(inspection_report, ensure_ascii=False)}

    要求：
    - 请先判断 query + inspection_report 对应的最合适 task_family。
    - 然后只填充这个 family 下定义过的 slots。不要返回多余的字段。
    - 如果用户在 query 中已经给出了某个参数，就原样填入 slots。
    - 如果用户没有提到某个可选参数，请设为 null。
    - 对中文脑区名称，请尽量转换为标准英文解剖名（如“海马体”→"Hippocampus"）。
    - debug.nl_steps 里用简短自然语言列出 3~7 步实现过程。
    """

    # 第一次 LLM 调用：粗分 family + 抽 raw slots
    resp = await client.chat.completions.create(
        model=INTENT_MODEL_NAME,
        messages=[
            {"role": "system", "content": INTENT_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        max_tokens=512,
        response_format={"type": "json_object"},
    )

    content = resp.choices[0].message.content
    obj = json.loads(content)

    task_family = obj.get("task_family", "unknown")
    raw_slots: Dict[str, Any] = obj.get("slots") or {}
    debug: Dict[str, Any] = obj.get("debug") or {}

    # ==== 新增：第二次 LLM 调用，对每个 slot 做“query 原文校验” ====
    verified_slots, verify_debug = await verify_slots_from_query_with_llm(
        query=query,
        raw_slots=raw_slots,
    )

    # 把 raw / verified 信息塞进 debug，方便你在 log 里分析
    debug.setdefault("intent_slots", {})
    debug["intent_slots"]["raw_slots"] = raw_slots
    debug["intent_slots"]["verified_slots"] = verified_slots
    debug["intent_slots"]["verify_debug"] = verify_debug

    # ==== 槽位规范化 + 必填校验：基于「校验后的」verified_slots ====
    slots_fixed, missing_required = validate_and_normalize_slots(
        task_family,
        verified_slots,
    )

    # 如果必填槽位缺失，我们直接把 family 降级为 'unknown'
    if missing_required:
        debug.setdefault("warnings", [])
        debug["warnings"].append(
            f"missing required slots for family '{task_family}': {missing_required}, fallback to 'unknown'"
        )
        task_family = "unknown"
        slots_fixed = {}

    return task_family, slots_fixed, debug


def validate_and_normalize_slots(task_family: str, slots: Dict[str, Any]):
    """
    - 根据 FAMILY_SLOT_SPECS:
      - 对可选 slot 填默认值
      - 对必填 slot 检查是否缺失
    - 顺便做一下类型转换 (比如 "0.2" -> 0.2)
    返回: (fixed_slots, missing_required: list[str])
    """
    spec = FAMILY_SLOT_SPECS.get(task_family)
    if not spec:
        return {}, []

    fixed = {}
    missing_required = []

    for name, meta in spec.items():
        raw = slots.get(name, None)

        if raw is None:
            # 用户没提且模型也没填
            if meta.get("required"):
                missing_required.append(name)
                continue
            # 可选 → 用默认值（如果有）
            if "default" in meta:
                fixed[name] = meta["default"]
            continue

        # 简单类型转换
        t = meta.get("type", "string")
        try:
            if t == "string":
                fixed[name] = str(raw).strip()
            elif t == "boolean":
                if isinstance(raw, bool):
                    fixed[name] = raw
                else:
                    fixed[name] = str(raw).strip().lower() in ("true", "1", "yes", "是")
            elif t == "number":
                fixed[name] = float(raw)
            elif t == "integer":
                fixed[name] = int(raw)
            else:
                fixed[name] = raw
        except Exception:
            # 转换失败：如果是必填，就算缺失；否则用默认
            if meta.get("required"):
                missing_required.append(name)
            elif "default" in meta:
                fixed[name] = meta["default"]

    return fixed, missing_required

import json
from app.config import client, PLANNER_MODEL_NAME  # 直接复用你本地的 Qwen Planner 模型

SLOT_VERIFY_MODEL = PLANNER_MODEL_NAME  # 也可以单独配一个小模型

async def verify_slots_from_query_with_llm(query: str, raw_slots: dict) -> tuple[dict, dict]:
    """
    第二次 LLM 调用：只做一件事，
    - 对每个 slot 检查：这个值是不是用户在 query 里【明确说过】的？
    - 如果不是，就把该 slot 视为未声明（mentioned=False），上层可以置为 None。

    返回：
      cleaned_slots: {slot_key: value_or_None}
      debug_info   : {slot_key: {value, mentioned, reason, display_name}}
    """

    # 没有 slot，直接返回
    if not raw_slots:
        return {}, {}

    # 把 slot key 映射成带“中文含义”的结构，发给 LLM 作为上下文
    slots_for_prompt = {}
    for key, value in raw_slots.items():
        if value in (None, ""):
            continue
        display = SLOT_DISPLAY_NAMES.get(key, key)
        slots_for_prompt[key] = {
            "value": value,
            "display_name": display,
        }

    if not slots_for_prompt:
        return {}, {}

    system_prompt = (
        "你是一个严格的审稿人，任务是：\n"
        "【仅根据用户原始 query 的中文内容】，判断每个候选槽位值是不是用户真的说过。\n\n"
        "重要规则：\n"
        "1. 你只能依赖 query 里的文字或非常直接的同义表述（例如“海马体”=“Hippocampus”），\n"
        "   不能因为这是常见默认值就当作用户说过。\n"
        "2. 如果 query 没有明显说明，就把该槽位记为 mentioned=false。\n"
        "3. 不要因为“这样做比较合理”就判定为 true，我们只关心“用户是否说过”。\n"
        "4. 输出一个 JSON 对象，格式严格如下：\n"
        "{\n"
        '  \"slots\": {\n'
        '    \"slot_key\": {\n'
        '      \"value\": <原值>,\n'
        '      \"mentioned\": true/false,\n'
        '      \"reason\": \"一句中文解释你为什么这么判断\",\n'
        '      \"display_name\": \"该槽位的人类含义（原样返回即可）\"\n'
        "    },\n"
        "    ...\n"
        "  }\n"
        "}\n"
        "不要在 JSON 外输出任何多余文本。"
    )

    user_prompt = (
        "用户原始 query 如下：\n"
        "----------------------\n"
        f"{query}\n"
        "----------------------\n\n"
        "下面是候选的槽位及其含义：\n"
        f"{json.dumps(slots_for_prompt, ensure_ascii=False, indent=2)}\n\n"
        "请逐个判断：在这个 query 中，用户是否明确说明了这些槽位的值？\n"
        "如果没有，就把该槽位的 mentioned 设为 false。"
    )

    resp = await client.chat.completions.create(
        model=SLOT_VERIFY_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,  # 不要创造性
        max_tokens=512,
        response_format={"type": "json_object"},
    )

    content = resp.choices[0].message.content
    data = json.loads(content)

    slots_result = data.get("slots", {}) if isinstance(data, dict) else {}

    cleaned_slots: dict = {}
    debug_info: dict = {}

    for key, info in slots_result.items():
        # 防御：info 结构可能不完整
        value = info.get("value") if isinstance(info, dict) else None
        mentioned = bool(info.get("mentioned")) if isinstance(info, dict) else False
        cleaned_slots[key] = value if mentioned else None
        debug_info[key] = {
            "value": value,
            "mentioned": mentioned,
            "reason": info.get("reason"),
            "display_name": info.get(
                "display_name",
                SLOT_DISPLAY_NAMES.get(key, key),
            ),
        }

    return cleaned_slots, debug_info
