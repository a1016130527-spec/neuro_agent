# app/agents/planner.py
import traceback
import asyncio
import json
import os
import re
from copy import deepcopy
from typing import List, Dict, Any, Optional

from app.config import client, PLANNER_MODEL_NAME, MODEL_CONFIG
from app.core.utils import extract_json_robust
from app.core.prompts import PLANNER_SYSTEM_PROMPT
from app.core.intent import classify_task_family_and_slots

PLANNER_MODEL = PLANNER_MODEL_NAME
JSON_FIX_MODEL_NAME = PLANNER_MODEL

# =========================
# 模板定义：静态图海马体侧化 / 矩阵小世界
# =========================

STATIC_LI_TEMPLATE: Dict[str, Any] = {
    "id": "static_lateralization",
    "branch": "branch_static_map",
    "pipeline": [
        {
            "step": 1,
            "action": "inspect_data",
            "parameters": {
                "file_path": "{input_path}"
            },
            "output_var": "inspect_result"
        },
        {
            "step": 2,
            "action": "preprocess_standardize_space",
            "parameters": {
                "source_file": "{input_path}",
                "output_path": "{dir}/{stem}_mni.nii.gz"
            },
            "output_var": "mni_data"
        },
        {
            "step": 3,
            "action": "parcellate_and_extract",
            "parameters": {
                "source_file": "{dir}/{stem}_mni.nii.gz",
                "atlas_name": "{atlas_name}",
                "output_path": "{dir}/{stem}_roi_data.json"
            },
            "output_var": "roi_data"
        },
        {
            "step": 4,
            "action": "calculate_lateralization",
            "parameters": {
                "source_file": "roi_data",
                "roi_name": "{roi_name}",
                "output_path": "{dir}/{stem}_lateralization.json"
            },
            "output_var": "lateralization_result"
        },
        {
            "step": 5,
            "action": "generate_report",
            "parameters": {
                "data": "lateralization_result"
            },
            "output_var": "report"
        }
    ],
}

MATRIX_SMALL_WORLD_TEMPLATE: Dict[str, Any] = {
    "id": "matrix_small_world",
    "branch": "branch_matrix",
    "pipeline": [
        {
            "step": 1,
            "action": "inspect_data",
            "parameters": {
                "file_path": "{input_path}"
            },
            "output_var": "inspect_result"
        },
        {
            "step": 2,
            "action": "load_connectivity_matrix",
            "parameters": {
                "source_file": "{input_path}"
            },
            "output_var": "conn_matrix"
        },
        {
            "step": 3,
            "action": "threshold_matrix",
            "parameters": {
                "matrix": "conn_matrix",
                "threshold": "{threshold}"
            },
            "output_var": "thresholded_matrix"
        },
        {
            "step": 4,
            "action": "compute_graph_metrics",
            "parameters": {
                "matrix": "thresholded_matrix"
            },
            "output_var": "graph_metrics"
        },
        {
            "step": 5,
            "action": "generate_report",
            "parameters": {
                "data": "graph_metrics"
            },
            "output_var": "report"
        }
    ],
}

STATIC_SMALL_WORLD_TEMPLATE: Dict[str, Any] = {
    "id": "static_small_world",
    "branch": "branch_static_map",
    "pipeline": [
        {
            "step": 1,
            "action": "inspect_data",
            "parameters": {
                "file_path": "{input_path}"
            },
            "output_var": "inspect_result"
        },
        {
            "step": 2,
            "action": "preprocess_standardize_space",
            "parameters": {
                "source_file": "{input_path}",
                "output_path": "{dir}/{stem}_mni.nii.gz"
            },
            "output_var": "mni_data"
        },
        {
            "step": 3,
            "action": "parcellate_and_extract",
            "parameters": {
                "source_file": "{dir}/{stem}_mni.nii.gz",
                "atlas_name": "{atlas_name}",
                "output_path": "{dir}/{stem}_roi_data.json"
            },
            "output_var": "roi_data"
        },
        {
            "step": 4,
            "action": "build_static_connectivity_matrix",
            "parameters": {
                "source_file": "{dir}/{stem}_roi_data.json"
            },
            "output_var": "conn_matrix"
        },
        {
            "step": 5,
            "action": "threshold_matrix",
            "parameters": {
                "matrix": "conn_matrix",
                "threshold": "{threshold}"
            },
            "output_var": "thresholded_matrix"
        },
        {
            "step": 6,
            "action": "compute_graph_metrics",
            "parameters": {
                "matrix": "thresholded_matrix"
            },
            "output_var": "graph_metrics"
        },
        {
            "step": 7,
            "action": "generate_report",
            "parameters": {
                "data": "graph_metrics"
            },
            "output_var": "report"
        }
    ],
}

STATIC_AUTO_ANNOT_TEMPLATE: Dict[str, Any] = {
    "id": "static_auto_annotation",
    "branch": "branch_static_map",
    "pipeline": [
        {
            "step": 1,
            "action": "inspect_data",
            "parameters": {
                "file_path": "{input_path}"
            },
            "output_var": "inspect_result"
        },
        {
            "step": 2,
            "action": "preprocess_standardize_space",
            "parameters": {
                "source_file": "{input_path}",
                "output_path": "{dir}/{stem}_mni.nii.gz"
            },
            "output_var": "mni_data"
        },
        {
            "step": 3,
            "action": "auto_annotate_static_map",
            "parameters": {
                "source_file": "{dir}/{stem}_mni.nii.gz",
                "atlas_name": "{atlas_name}",
                "threshold": "{threshold}",
                "top_k": "{top_k}",
                "output_path": "{dir}/{stem}_annotated.json"
            },
            "output_var": "annotation_result"
        },
        {
            "step": 4,
            "action": "generate_report",
            "parameters": {
                "data": "annotation_result"
            },
            "output_var": "report"
        }
    ],
}

STATIC_REGION_ENRICHMENT_TEMPLATE: Dict[str, Any] = {
    "id": "static_region_enrichment",
    "branch": "branch_static_map",
    "pipeline": [
        {
            "step": 1,
            "action": "inspect_data",
            "parameters": {
                "file_path": "{input_path}"
            },
            "output_var": "inspect_result"
        },
        {
            "step": 2,
            "action": "preprocess_standardize_space",
            "parameters": {
                "source_file": "{input_path}",
                "output_path": "{dir}/{stem}_mni.nii.gz"
            },
            "output_var": "mni_data"
        },
        {
            "step": 3,
            "action": "region_functional_enrichment",
            "parameters": {
                "source_file": "{dir}/{stem}_mni.nii.gz",
                "region_mode": "{region_mode}",
                "top_k_terms": "{top_k_terms}",
                "permubot": "{permubot}",
                "permu_mode": "{permu_mode}",
                "permu_times": "{permu_times}",
                "output_path": "{dir}/{stem}_enrichment.json"
            },
            "output_var": "enrichment_result"
        },
        {
            "step": 4,
            "action": "generate_report",
            "parameters": {
                "data": "enrichment_result"
            },
            "output_var": "report"
        }
    ],
}

STATIC_GENE_ENRICHMENT_TEMPLATE: Dict[str, Any] = {
    "id": "static_gene_enrichment",
    "branch": "branch_static_map",
    "pipeline": [
        {
            "step": 1,
            "action": "inspect_data",
            "parameters": {
                "file_path": "{input_path}"
            },
            "output_var": "inspect_result"
        },
        {
            "step": 2,
            "action": "preprocess_standardize_space",
            "parameters": {
                "source_file": "{input_path}",
                "output_path": "{dir}/{stem}_mni.nii.gz"
            },
            "output_var": "mni_data"
        },
        {
            "step": 3,
            "action": "region_gene_enrichment",
            "parameters": {
                "source_file": "{dir}/{stem}_mni.nii.gz",
                "region_mode": "{region_mode}",
                "roi_size": "{roi_size}",
                "sample_thres": "{sample_thres}",
                "top_k_genes": "{top_k_genes}",
                "permubot": "{permubot}",
                "permu_mode": "{permu_mode}",
                "permu_times": "{permu_times}",
                "output_path": "{dir}/{stem}_gene_enrichment.json"
            },
            "output_var": "gene_enrichment_result"
        },
        {
            "step": 4,
            "action": "generate_report",
            "parameters": {
                "data": "gene_enrichment_result"
            },
            "output_var": "report"
        }
    ],
}

MATRIX_FC_ENRICHMENT_TEMPLATE: Dict[str, Any] = {
    "id": "matrix_fc_enrichment",
    "branch": "branch_matrix",
    "pipeline": [
        {
            "step": 1,
            "action": "inspect_data",
            "parameters": {
                "file_path": "{input_path}"
            },
            "output_var": "inspect_result"
        },
        {
            "step": 2,
            "action": "load_connectivity_matrix",
            "parameters": {
                "file": "{input_path}"
            },
            "output_var": "conn_matrix"
        },
        {
            "step": 3,
            "action": "fc_functional_enrichment",
            "parameters": {
                "fc_data": "conn_matrix",
                "act_perc": "{act_perc}",
                "fc_threshold": "{fc_threshold}",
                "permubot": "{permubot}",
                "permu_times": "{permu_times}",
                "top_k_terms": "{top_k_terms}",
                "output_path": "{dir}/{stem}_fc_enrichment.json"
            },
            "output_var": "fc_enrichment_result"
        },
        {
            "step": 4,
            "action": "generate_report",
            "parameters": {
                "data": "fc_enrichment_result"
            },
            "output_var": "report"
        }
    ],
}

STATIC_GENE_EXPRESSION_MAP_TEMPLATE: Dict[str, Any] = {
    "id": "static_gene_expression_map",
    "branch": "branch_static_map",
    "pipeline": [
        {
            "step": 1,
            "action": "inspect_data",
            "parameters": {
                "file_path": "{input_path}"
            },
            "output_var": "inspect_result"
        },
        {
            "step": 2,
            "action": "gene_expression_map",
            "parameters": {
                "gene_names": "{gene_names}",
                "roi_size": "{roi_size}",
                "smooth_sigma": "{smooth_sigma}",
                "output_path": "{dir}/{stem}_gene_map.nii.gz"
            },
            "output_var": "gene_map_result"
        },
        {
            "step": 3,
            "action": "generate_report",
            "parameters": {
                "data": "gene_map_result"
            },
            "output_var": "report"
        }
    ],
}

STATIC_GENE_EXPRESSION_DECODING_TEMPLATE: Dict[str, Any] = {
    "id": "static_gene_expression_decoding",
    "branch": "branch_static_map",
    "pipeline": [
        {
            "step": 1,
            "action": "inspect_data",
            "parameters": {
                "file_path": "{input_path}"
            },
            "output_var": "inspect_result"
        },
        {
            "step": 2,
            "action": "preprocess_standardize_space",
            "parameters": {
                "source_file": "{input_path}",
                "output_path": "{dir}/{stem}_mni.nii.gz"
            },
            "output_var": "mni_data"
        },
        {
            "step": 3,
            "action": "gene_expression_decoding",
            "parameters": {
                "source_file": "{dir}/{stem}_mni.nii.gz",
                "roi_size": "{roi_size}",
                "method": "{method}",
                "top_k_genes": "{top_k_genes}",
                "output_path": "{dir}/{stem}_gene_decoding.json"
            },
            "output_var": "gene_decoding_result"
        },
        {
            "step": 4,
            "action": "generate_report",
            "parameters": {
                "data": "gene_decoding_result"
            },
            "output_var": "report"
        }
    ],
}

RECEPTOR_GENE_COLOCALIZATION_TEMPLATE: Dict[str, Any] = {
    "id": "receptor_gene_colocalization",
    "branch": "branch_static_map",
    "pipeline": [
        {
            "step": 1,
            "action": "inspect_data",
            "parameters": {
                "file_path": "{input_path}"
            },
            "output_var": "inspect_result"
        },
        {
            "step": 2,
            "action": "receptor_gene_colocalization",
            "parameters": {
                "receptor_map_path": "{receptor_map_path}",
                "receptor_name": "{receptor_name}",
                "receptor_space": "{receptor_space}",
                "neuromaps_cache_dir": "{neuromaps_cache_dir}",
                "gene_names": "{gene_names}",
                "gene_map_path": "{gene_map_path}",
                "gene_map_output_path": "{dir}/{stem}_gene_map.nii.gz",
                "roi_size": "{roi_size}",
                "smooth_sigma": "{smooth_sigma}",
                "method": "{method}",
                "null_method": "{null_method}",
                "permu_times": "{permu_times}",
                "output_path": "{dir}/{stem}_receptor_gene_coloc.json"
            },
            "output_var": "receptor_gene_coloc_result"
        },
        {
            "step": 3,
            "action": "generate_report",
            "parameters": {
                "data": "receptor_gene_coloc_result"
            },
            "output_var": "report"
        }
    ],
}

TASK_TEMPLATES: Dict[str, Dict[str, Any]] = {
    "static_lateralization": STATIC_LI_TEMPLATE,
    "static_annotation": STATIC_AUTO_ANNOT_TEMPLATE,
    "matrix_small_world": MATRIX_SMALL_WORLD_TEMPLATE,
    "static_small_world": STATIC_SMALL_WORLD_TEMPLATE,   # 新增
    "static_region_enrichment": STATIC_REGION_ENRICHMENT_TEMPLATE,
    "static_gene_enrichment": STATIC_GENE_ENRICHMENT_TEMPLATE,
    "matrix_fc_enrichment": MATRIX_FC_ENRICHMENT_TEMPLATE,
    "static_gene_expression_map": STATIC_GENE_EXPRESSION_MAP_TEMPLATE,
    "static_gene_expression_decoding": STATIC_GENE_EXPRESSION_DECODING_TEMPLATE,
    "receptor_gene_colocalization": RECEPTOR_GENE_COLOCALIZATION_TEMPLATE,
}

TEMPLATES: List[Dict[str, Any]] = [
    STATIC_LI_TEMPLATE,
    STATIC_AUTO_ANNOT_TEMPLATE,
    MATRIX_SMALL_WORLD_TEMPLATE,
    STATIC_SMALL_WORLD_TEMPLATE,                         # 新增
    STATIC_REGION_ENRICHMENT_TEMPLATE,
    STATIC_GENE_ENRICHMENT_TEMPLATE,
    MATRIX_FC_ENRICHMENT_TEMPLATE,
    STATIC_GENE_EXPRESSION_MAP_TEMPLATE,
    STATIC_GENE_EXPRESSION_DECODING_TEMPLATE,
    RECEPTOR_GENE_COLOCALIZATION_TEMPLATE,
]

# 每个 slot 的“人类可读含义”，仅用在二次验证的 prompt 里
SLOT_DISPLAY_NAMES = {
    "roi_name": "脑图的 ROI 目标脑区（例如：海马体、杏仁核等）",
    "atlas_name": "使用的脑区图谱名称（例如：AAL、Schaefer 等）",
    "threshold": "做统计/激活判断时使用的阈值（例如：2.3 或 p<0.05 对应的 Z/T）",
    "top_k": "在结果中只保留前 N 个最显著的脑区（top-N 个 ROI 的个数）",
    "region_mode": "区域处理方式（by_label / all_nonzero）",
    "top_k_terms": "每个区域返回的最显著功能词条数量",
    "permubot": "是否执行置换检验",
    "permu_mode": "置换方式（random / contiguous / clusters）",
    "permu_times": "置换次数",
    "roi_size": "Allen ROI 球的尺寸（3/6/9mm）",
    "sample_thres": "至少多少 ROIs 映射到该区域才纳入分析",
    "top_k_genes": "返回的基因数量（top-N）",
    "act_perc": "FC 富集时，区域激活比例阈值",
    "fc_threshold": "从矩阵提取 FC 时的阈值（绝对值）",
    "gene_names": "基因名称列表（用空格或逗号分隔）",
    "smooth_sigma": "平滑核大小（sigma）",
    "method": "相关性方法（pearson / spearman）",
    # 以后可以继续加，比如 matrix_small_world 的 graph_type / weighted 等
}


def extract_slots_for_template(template_id: str, query: str) -> Dict[str, Any]:
    """
    从用户 query 中抽取模板需要的槽位（roi_name / atlas_name / threshold 等）。
    先写一个非常粗的版本，后续你可以换成 LLM / 规则更复杂的版本。
    """
    slots: Dict[str, Any] = {}
    q_lower = query.lower()

    if template_id == "static_lateralization":
        # ROI 名：只要出现“海马”或 hippocamp，就认为是海马体
        if "海马" in query:
            slots["roi_name"] = "Hippocampus"
        elif "hippocamp" in q_lower:
            slots["roi_name"] = "Hippocampus"
        else:
            # 默认给一个合理的 ROI，防止为空
            slots["roi_name"] = "Hippocampus"

        # 图谱：如果没说，就走 AAL
        if "schaefer" in q_lower:
            slots["atlas_name"] = "Schaefer"
        else:
            slots["atlas_name"] = "AAL"

    elif template_id == "matrix_small_world":
        # 阈值：很粗暴地抓一个 0.x 出来
        m = re.search(r"0\.\d+", q_lower)
        if m:
            try:
                slots["threshold"] = float(m.group(0))
            except Exception:
                pass
    elif template_id == "static_small_world":
        # 图谱：如果没说，就走 AAL
        if "schaefer" in q_lower:
            slots["atlas_name"] = "Schaefer"
        else:
            slots["atlas_name"] = "AAL"

        # 阈值同样从 query 里抓 0.x
        m = re.search(r"0\.\d+", q_lower)
        if m:
            try:
                slots["threshold"] = float(m.group(0))
            except Exception:
                pass
    elif template_id == "static_region_enrichment":
        if "合并" in query or "all_nonzero" in q_lower:
            slots["region_mode"] = "all_nonzero"
    elif template_id == "static_gene_enrichment":
        if "合并" in query or "all_nonzero" in q_lower:
            slots["region_mode"] = "all_nonzero"
        if "3mm" in q_lower:
            slots["roi_size"] = 3
        elif "9mm" in q_lower:
            slots["roi_size"] = 9
        elif "6mm" in q_lower:
            slots["roi_size"] = 6
    elif template_id == "matrix_fc_enrichment":
        m = re.search(r"0\.\d+", q_lower)
        if m:
            try:
                slots["fc_threshold"] = float(m.group(0))
            except Exception:
                pass
    elif template_id == "static_gene_expression_map":
        m = re.search(r"0\.\d+", q_lower)
        if m:
            try:
                slots["smooth_sigma"] = float(m.group(0))
            except Exception:
                pass

    return slots


def instantiate_template(
    template: Dict[str, Any],
    *,
    input_path: str,
    slots: Dict[str, Any],
) -> Dict[str, Any]:
    """
    把模板里的占位符填成真实路径/参数，返回 {"pipeline": [...]} 结构。
    - input_path: inspection_report["path"]
    - slots: 来自 classify_task_family 的模型输出
    """
    plan = deepcopy(template)
    pipeline = plan.get("pipeline", [])

    # 1. 路径相关
    dir_ = os.path.dirname(input_path) or "."
    filename = os.path.basename(input_path)

    if filename.endswith(".nii.gz"):
        stem = filename[:-7]
    else:
        stem = os.path.splitext(filename)[0]

    # 2. 构造 format 上下文
    ctx: Dict[str, Any] = {
        "input_path": input_path,
        "dir": dir_,
        "stem": stem,
    }
    ctx.update(slots or {})

    # 一些兜底默认值（避免 slots 缺失）
    ctx.setdefault("atlas_name", "AAL")
    ctx.setdefault("roi_name", "Hippocampus")
    ctx.setdefault("threshold", 0.2)
    ctx.setdefault("top_k", 10)
    ctx.setdefault("region_mode", "by_label")
    ctx.setdefault("top_k_terms", 20)
    ctx.setdefault("permubot", False)
    ctx.setdefault("permu_mode", "random")
    ctx.setdefault("permu_times", 100)
    ctx.setdefault("roi_size", 6)
    ctx.setdefault("sample_thres", 5)
    ctx.setdefault("top_k_genes", 50)
    ctx.setdefault("act_perc", 0.0)
    ctx.setdefault("fc_threshold", 0.0)
    ctx.setdefault("gene_names", "")
    ctx.setdefault("smooth_sigma", 1.5)
    ctx.setdefault("method", "spearman")

    # 3. 替换 parameters
    for step in pipeline:
        params = step.get("parameters") or {}
        for k, v in list(params.items()):
            if isinstance(v, str):
                try:
                    params[k] = v.format(**ctx)
                except Exception:
                    # format 失败就不替换
                    pass
        step["parameters"] = params

    # 4. 重新编号 step
    for i, step in enumerate(pipeline, start=1):
        step["step"] = i

    return {"pipeline": pipeline}


# =========================================================
# 0. 工具 schema（给 Step2 使用）
# =========================================================

TOOLBOX_SCHEMA: Dict[str, Dict[str, Any]] = {
    "inspect_data": {
        "description": "检查输入文件类型和形状，返回 inspection_report。",
        "required_params": ["file_path"],
    },
    "preprocess_standardize_space": {
        "description": "将 NIfTI/CIFTI/GIfTI 转换并标准化至 MNI 体素空间（输出 NIfTI）。",
        "required_params": ["source_file"],
    },
    "parcellate_and_extract": {
        "description": "根据 atlas 对脑图进行 parcellation，并导出 ROI JSON。",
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
    "generate_report": {
        "description": "对某个中间结果生成报告摘要。",
        "required_params": ["data"],
    },
    # 如果你后面还用到矩阵工具，可以直接在这里用上
    "load_connectivity_matrix": {
        "description": "加载已有连接矩阵（矩阵文件/nifti/csv）。",
        "required_params": ["file"],
    },
    "threshold_matrix": {
        "description": "对连接矩阵做阈值处理。",
        "required_params": ["matrix"],
    },
    "compute_graph_metrics": {
        "description": "基于连接矩阵计算图论指标（如 small-worldness）。",
        "required_params": ["matrix"],
    },
    "build_static_connectivity_matrix": {
        "description": "从静态 ROI JSON 构造形态学相似性连接矩阵。",
        "required_params": ["source_file"],
    },
    "gene_expression_decoding": {
        "description": "将静态脑图与全基因表达模式做空间相关，输出最相似基因列表。",
        "required_params": ["source_file"],
    },

}

# =========================================================
# 1. 两个新的 System Prompt（Step1 & Step2）
# =========================================================

STEP1_SYSTEM_PROMPT = r"""
你是一个神经影像分析任务的「步骤拆解助手」。

只做一件事：
在【不考虑具体工具名字、不提函数名】的前提下，
用自然语言列出完成该任务需要的关键子步骤。

要求：
- 用有编号的步骤（1. 2. 3. ...），每行一个步骤
- 描述尽量具体，比如：
  - 检查输入脑图数据类型和维度
  - 将脑图标准化到标准空间（如 MNI 模板）
  - 使用脑区图谱进行分割，得到各 ROI 的数值
  - 计算左右海马体的侧化指数
- 不要输出 JSON，不要出现任何工具/函数名。
"""

STEP2_SYSTEM_PROMPT = r"""
你是一个「工具映射助手」。

输入：
1）用户原始需求
2）自然语言子步骤列表
3）toolbox_schema（可用工具的名字和描述）
4）inspection_report（包含 has_file/path/recommendation 等）

目标：
- 根据这些信息，判断应该使用哪些工具（tool name），并输出一个 JSON：
  {
    "tools": ["tool_1", "tool_2", "..."]
  }

要求：
- tools 数组中的每个元素，必须是 toolbox_schema 的 key
- 一般按执行顺序排序
- 只输出 JSON 对象本身，不要加解释
"""

# =========================================================
# 2. JSON 修复 + 解析（保持你原来的逻辑）
# =========================================================

async def _fix_json_with_llm(raw_text: str):
    """
    使用第二次 LLM 调用，把上游 Planner 的混合输出清洗成【严格合法的 JSON 对象】。
    - 默认用 JSON_FIX_MODEL_NAME（现在等于 PLANNER_MODEL）
    - 要求模型只输出 JSON，不要输出任何解释
    """
    try:
        fix_system_prompt = (
            "你是一个 JSON 修复器，只做一件事："
            "从给定的文本中提取并修复唯一的 JSON 对象。\n"
            "要求：\n"
            "1. 顶层必须是一个对象，且至少包含字段 'pipeline'（数组），"
            "   可以额外包含 'reasoning'（字符串）。\n"
            "2. 'pipeline' 内每个元素允许的字段只有：'step', 'action', 'parameters', 'output_var'（可选）。\n"
            "3. 禁止在 JSON 外输出任何文字、注释或解释，回复中只能有一个合法的 JSON 对象。"
        )

        fix_user_prompt = (
            "下面是上游 Planner 模型的原始输出，它可能包含思考过程、注释、"
            "以及不合法的 JSON 片段。\n\n"
            "=== 原始输出开始 ===\n"
            f"{raw_text}\n"
            "=== 原始输出结束 ===\n\n"
            "请你从中提取并修复唯一的 JSON 对象，只返回 JSON 本体，不要添加解释。"
        )

        resp = await client.chat.completions.create(
            model=JSON_FIX_MODEL_NAME,
            messages=[
                {"role": "system", "content": fix_system_prompt},
                {"role": "user", "content": fix_user_prompt},
            ],
            temperature=0,
            max_tokens=4096,
            response_format={"type": "json_object"},
        )

        fixed_content = resp.choices[0].message.content
        return json.loads(fixed_content)
    except Exception as e:
        print("❌ [_fix_json_with_llm] JSON 修复失败:", repr(e))
        return None


async def _parse_plan_from_text(full_content: str):
    """
    尝试从 Planner 的原始输出中解析出 plan JSON。
    解析策略（从强到弱）：
    1. 直接 json.loads(full_content)
    2. extract_json_robust(full_content)
    3. 截取第一个 '{' 到最后一个 '}' 再 json.loads
    4. 调用第二次 LLM (_fix_json_with_llm) 做 JSON 清洗
    """
    try:
        return json.loads(full_content)
    except Exception:
        pass

    try:
        plan_json = extract_json_robust(full_content)
        if plan_json:
            return plan_json
    except Exception as e:
        print("⚠️ [Planner] extract_json_robust 解析失败:", repr(e))

    try:
        start = full_content.find("{")
        end = full_content.rfind("}")
        if start != -1 and end != -1 and end > start:
            pure_json_str = full_content[start : end + 1]
            return json.loads(pure_json_str)
    except Exception as e:
        print("⚠️ [Planner] 花括号截取解析失败:", repr(e))

    print("🧹 [Planner] 尝试使用第二次 LLM 调用修复 JSON ...")
    plan_json = await _fix_json_with_llm(full_content)
    if plan_json is not None:
        return plan_json

    return None


def compute_safe_max_output_tokens(
    model_name: str,
    input_tokens_est: int,
    desired_output: int | None = None,
    min_output: int = 256,
) -> int:
    cfg = MODEL_CONFIG[model_name]
    max_context = cfg["max_context"]
    desired_output = desired_output or cfg["default_max_output"]

    base_margin = 200
    percent_margin = int(max_context * 0.10)  # 10%
    safety_margin = max(base_margin, percent_margin)

    remaining = max_context - input_tokens_est - safety_margin

    if remaining <= 0:
        raise ValueError(
            f"Prompt too long for {model_name}: "
            f"input≈{input_tokens_est}, remaining={remaining}, "
            f"max_context={max_context}, safety_margin={safety_margin}"
        )

    max_out = min(desired_output, remaining)

    if max_out < min_output:
        raise ValueError(
            f"Not enough room for minimum output: "
            f"input≈{input_tokens_est}, remaining={remaining}, "
            f"min_output={min_output}"
        )

    return max_out


def _rough_token_count(text: str) -> int:
    """
    不引入 tokenizer 依赖的粗略估计：英文≈4 chars/token，中文≈1.5 chars/token
    """
    n_chars = len(text)
    return int(n_chars / 3)


# =========================================================
# 3. 两阶段：Step1（拆步骤）+ Step2（映射工具）+ 规则补齐
# =========================================================

async def _step1_nl_steps(query: str, inspection_report: dict) -> str:
    """
    阶段 1：从 query (+ inspection_report) 拆出自然语言步骤列表。
    """
    insp_json = json.dumps(inspection_report, ensure_ascii=False, indent=2)
    user_prompt = (
        f"用户需求：\n{query}\n\n"
        f"inspection_report：\n{insp_json}\n\n"
        "请只用自然语言列出完成该任务的关键子步骤（不要提工具名）。"
    )

    resp = await client.chat.completions.create(
        model=PLANNER_MODEL,
        messages=[
            {"role": "system", "content": STEP1_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        max_tokens=1024,
    )
    return resp.choices[0].message.content or ""


async def _step2_infer_tools(
    query: str,
    nl_steps: str,
    inspection_report: dict,
) -> List[str]:
    """
    阶段 2：基于自然语言步骤 + toolbox_schema + inspection_report 推出工具名列表。
    """
    toolbox_json = json.dumps(TOOLBOX_SCHEMA, ensure_ascii=False, indent=2)
    insp_json = json.dumps(inspection_report, ensure_ascii=False, indent=2)

    user_prompt = f"""
用户原始需求：
{query}

自然语言步骤列表：
{nl_steps}

inspection_report：
{insp_json}

可用 toolbox_schema：
{toolbox_json}

请只返回 JSON：
{{
  "tools": ["tool_1", "tool_2", "..."]
}}
""".strip()

    resp = await client.chat.completions.create(
        model=PLANNER_MODEL,
        messages=[
            {"role": "system", "content": STEP2_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.0,
        max_tokens=512,
        response_format={"type": "json_object"},
    )
    raw = resp.choices[0].message.content or ""
    try:
        obj = json.loads(raw)
        tools = obj.get("tools") if isinstance(obj, dict) else []
    except Exception:
        print("⚠️ [Planner] Step2 JSON 解析失败，raw:", raw)
        tools = []

    # 过滤非法工具名 + 去重保持顺序
    filtered: List[str] = []
    for t in tools or []:
        name = str(t)
        if name in TOOLBOX_SCHEMA and name not in filtered:
            filtered.append(name)
    return filtered


def _post_process_tools(tools: List[str], inspection_report: dict) -> List[str]:
    """
    在模型预测的 tools 基础上，用规则补齐一些「基础 plumbing」：
      - 有文件就强制加 inspect_data
      - 静态图 / fMRI 推荐加 preprocess_standardize_space
    """
    tools = list(dict.fromkeys(tools))  # 去重保持顺序

    has_file = inspection_report.get("has_file")
    rec = inspection_report.get("recommendation")

    # 1) 凡是涉及文件分析的任务，统一加 inspect_data 作为第一步
    if has_file and "inspect_data" not in tools:
        tools.insert(0, "inspect_data")

    # 2) 对静态脑图 / fMRI，建议保证 preprocess_standardize_space 存在
    if rec in ("branch_static_map", "branch_fmri") and "preprocess_standardize_space" not in tools:
        idx = 1 if "inspect_data" in tools else 0
        tools.insert(idx, "preprocess_standardize_space")

    return tools


async def _infer_required_tools_from_query(
    query: str,
    inspection_report: dict,
) -> Dict[str, Any]:
    try:
        nl_steps = await _step1_nl_steps(query, inspection_report)
    except Exception as e:
        print("⚠️ [Planner] Step1 失败:", repr(e))
        nl_steps = ""

    try:
        tools_llm = await _step2_infer_tools(query, nl_steps, inspection_report)
    except Exception as e:
        print("⚠️ [Planner] Step2 失败:", repr(e))
        tools_llm = []

    tools_final = _post_process_tools(tools_llm, inspection_report)

    return {
        "nl_steps": nl_steps,
        "tools_llm": tools_llm,         # 新增：原始 LLM 工具列表
        "required_tools": tools_final,  # 规则补齐后的最终列表
    }




# =========================================================
# 4. Planner 主体（Streaming）—— 集成两阶段结果
# =========================================================

async def planner_agent(query: str, inspection_report: dict):
    """
    接收 query 和 已经生成好的 inspection_report
    负责：
      0. 先尝试走“模板模式”：命中本地模板就直接返回 pipeline，不调用 LLM Planner
      1. 若没命中模板，再调用大模型生成规划 JSON（Streaming）
      2. 将规划过程增量推给前端 (planner_chunk)
      3. 在流结束后，使用多层兜底逻辑解析出 plan_json
      4. 把最终的 plan_json 通过 planner_finish 发送给前端
    """
    print("🧠 [Planner] Starting...")

    branch = inspection_report.get("recommendation")
    input_path = inspection_report.get("path")

    # 1) 任务家族分类 + 槽位抽取
    task_family, slots, debug_intent = await classify_task_family_and_slots(
        query, inspection_report
    )

    print("====== [Planner Debug] Two-Stage Output ======")
    print("Query:", query)
    print("inspection_report:", inspection_report)
    print("--- task_family:", task_family)
    print("slots:", slots)
    print("debug_intent:", debug_intent)

     # ✅ 兜底修正：静态图 + 小世界 -> 强行归为 static_small_world
    if branch == "branch_static_map" and task_family == "matrix_small_world":
        print("⚠️ [Planner] Overriding task_family matrix_small_world -> static_small_world "
              "because recommendation=branch_static_map (static map, not matrix).")
        task_family = "static_small_world"
        
    # 2) 显式根据 task_family + branch 选择模板（不要再用原来的 select_template 那套模糊匹配）
    #    对于静态图分析，branch_fmri 与 branch_static_map 走同一套模板
    tpl_branch = "branch_static_map" if branch == "branch_fmri" else branch
    tpl = None
    if tpl_branch == "branch_static_map" and task_family == "static_lateralization":
        tpl = STATIC_LI_TEMPLATE
    elif tpl_branch == "branch_static_map" and task_family == "static_annotation":
        tpl = STATIC_AUTO_ANNOT_TEMPLATE
    elif tpl_branch == "branch_static_map" and task_family == "static_small_world":
        tpl = STATIC_SMALL_WORLD_TEMPLATE   
    elif tpl_branch == "branch_static_map" and task_family == "static_region_enrichment":
        tpl = STATIC_REGION_ENRICHMENT_TEMPLATE
    elif tpl_branch == "branch_static_map" and task_family == "static_gene_enrichment":
        tpl = STATIC_GENE_ENRICHMENT_TEMPLATE
    elif tpl_branch == "branch_static_map" and task_family == "static_gene_expression_map":
        tpl = STATIC_GENE_EXPRESSION_MAP_TEMPLATE
    elif tpl_branch == "branch_static_map" and task_family == "static_gene_expression_decoding":
        tpl = STATIC_GENE_EXPRESSION_DECODING_TEMPLATE
    elif tpl_branch == "branch_static_map" and task_family == "receptor_gene_colocalization":
        tpl = RECEPTOR_GENE_COLOCALIZATION_TEMPLATE
    elif branch == "branch_matrix" and task_family == "matrix_fc_enrichment":
        tpl = MATRIX_FC_ENRICHMENT_TEMPLATE
    elif branch == "branch_matrix" and task_family == "matrix_small_world":
        tpl = MATRIX_SMALL_WORLD_TEMPLATE

    if tpl is not None:
        # 使用 slots 实例化模板
        plan_json = instantiate_template(
            tpl,
            input_path=input_path,
            slots=slots,
        )

        print(f"✅ [Planner] Using template for task_family={task_family}")
        print("🧩 [Planner] Template-based pipeline:", json.dumps(plan_json, ensure_ascii=False, indent=2))

        # （可选）给前端发一个 debug 事件
        yield {
            "type": "planner_debug",
            "mode": "template",
            "task_family": task_family,
            "slots": slots,
            "pipeline": plan_json.get("pipeline", []),
        }

        # 以 JSON 形式流式吐给前端显示（按行逐步输出）
        pretty = json.dumps(plan_json, ensure_ascii=False, indent=2)
        for line in pretty.splitlines(keepends=True):
            yield {"type": "planner_chunk", "content": line}
            # 让事件循环有机会刷新 SSE
            await asyncio.sleep(0)

        # ✅ 关键：直接结束，不再 fallback 到 Streaming Planner
        yield {"type": "planner_finish", "plan": plan_json}
        return

    # 3) 模板命不中的场景，才回退到 Streaming Planner
    print("📦 [Planner] No template matched, fallback to streaming planner...")

    # 简单一致性检查：branch 与 家族是否匹配
    def branch_compatible(tf: str, br: str | None) -> bool:
        if not br:
            return True
        if tf == "matrix_small_world":
            return br == "branch_matrix"
        if tf in ("static_lateralization", "static_annotation", "static_region_enrichment", "static_gene_enrichment", "static_gene_expression_map", "static_gene_expression_decoding", "static_small_world"):
            return br == "branch_static_map"
        if tf == "matrix_fc_enrichment":
            return br == "branch_matrix"
        return True  # other 或 其它未知情况，先放行
  

    # =========================
    # 1. 如果没命中模板，回退到原有的 LLM Planner 流程
    # =========================

    # 构造更强的引导性 Prompt（用于 user message）
    system_report_str = f"""
    [System Auto-Inspection Report]
    - Status: {inspection_report.get('has_file')}
    - File Path: {inspection_report.get('path')}
    - Recommendation: {inspection_report.get('recommendation')}
    """

    # 明确命令：必须给 JSON pipeline
    user_prompt = f"""
    User Query: {query}
    
    {system_report_str}
    
    COMMAND: Based on the 'Recommendation' above, generate the JSON execution pipeline immediately.
    You MUST respond with a single JSON object.
    The top-level object MUST contain at least the key "pipeline".
    The "pipeline" MUST be an array of steps, each with: "step", "action", "parameters", and optional "output_var".
    Do NOT add comments or explanations inside the JSON.
    """

    # 为了兼容原代码，保留 prompt 变量名
    prompt = user_prompt

    full_content = ""
    json_started = False
    brace_stack = 0
    MODEL_MAX_LEN = 4096

    def rough_token_count(text: str) -> int:
        n_chars = len(text)
        return int(n_chars / 3)

    input_tokens_est = rough_token_count(PLANNER_SYSTEM_PROMPT + prompt)

    safety_margin = 200
    max_tokens_safe = max(256, MODEL_MAX_LEN - input_tokens_est - safety_margin)

    MAX_OUT_TOKENS = compute_safe_max_output_tokens(
        model_name=PLANNER_MODEL,
        input_tokens_est=input_tokens_est,
    )

    print(f"[Planner] input_tokens_est={input_tokens_est}, MAX_OUT_TOKENS={MAX_OUT_TOKENS}")
    try:
        stream = await client.chat.completions.create(
            model=PLANNER_MODEL,
            messages=[
                {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=MAX_OUT_TOKENS,
            stream=True,
            response_format={"type": "json_object"},
        )

        async for chunk in stream:
            delta = chunk.choices[0].delta.content
            if not delta:
                continue

            full_content += delta

            if not json_started:
                start_idx = delta.find('{')
                if start_idx != -1:
                    json_started = True
                    brace_stack += delta.count('{') - delta.count('}')
                    valid_part = delta[start_idx:]
                    yield {"type": "planner_chunk", "content": valid_part}
                else:
                    continue
            else:
                brace_stack += delta.count('{') - delta.count('}')
                yield {"type": "planner_chunk", "content": delta}

        print(f"\n🔍 [Planner Debug] Full Content Len: {len(full_content)}")

        plan_json = await _parse_plan_from_text(full_content)

        if plan_json:
            yield {"type": "planner_finish", "plan": plan_json}
        else:
            print("❌ [Planner Error] 无法从模型输出中解析出有效的 JSON。Raw output:")
            print(full_content)
            yield {
                "type": "error",
                "message": "Failed to generate valid JSON plan. Model output format invalid.",
            }

    except Exception as e:
        traceback.print_exc()
        yield {"type": "error", "message": str(e)}

# =========================================================
# 5. 离线评估：接口保持不变
# =========================================================

async def get_plan_json(query: str, inspection_report: dict) -> Dict[str, Any]:
    """
    离线评估用：调用 planner_agent，一直等到 planner_finish，
    返回最终解析出来的 plan_json。若失败则抛异常。
    """
    from app.agents.planner import planner_agent  # 按实际路径改

    plan = None
    async for event in planner_agent(query, inspection_report):
        if not isinstance(event, dict):
            continue
        if event.get("type") == "planner_finish":
            plan = event.get("plan")
            break
        if event.get("type") == "error":
            raise RuntimeError(f"Planner error: {event.get('message')}")
    if plan is None:
        raise RuntimeError("Planner finished without returning a plan_json")
    return plan
