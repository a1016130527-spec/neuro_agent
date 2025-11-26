# 文件: tools/build_planner_dataset.py

import json
from pathlib import Path

# 复用你项目里的系统 prompt
from app.core.prompts import PLANNER_SYSTEM_PROMPT

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
OUT_PATH = DATA_DIR / "planner_lora_train.jsonl"

# 这里用你现在常用的测试文件名
DEFAULT_NIFTI = "temp_data/functional_connectivity_0_0_0.nii.gz"


def build_inspection_report(path: str):
    """模拟 inspect_data 的返回，用于拼 user_prompt"""
    return {
        "has_file": True,
        "path": path,
        "is_matrix": False,
        "is_nifti": True,
        "ndim": 4,
        "shape": [91, 109, 91, 1],
        "recommendation": "branch_static_map",
    }


def build_user_prompt(query: str, inspection_report: dict) -> str:
    """严格对齐你 planner_agent 里拼出来的 user_prompt"""

    system_report_str = f"""
    [System Auto-Inspection Report]
    - Status: {inspection_report.get('has_file')}
    - File Path: {inspection_report.get('path')}
    - Recommendation: {inspection_report.get('recommendation')}
    """

    user_prompt = f"""
User Query: {query}

{system_report_str}

COMMAND: Based on the 'Recommendation' above, generate the JSON execution pipeline immediately.
You MUST respond with a single JSON object.
The top-level object MUST contain at least the key "pipeline".
The "pipeline" MUST be an array of steps, each with: "step", "action", "parameters", and optional "output_var".
Do NOT add comments or explanations inside the JSON.
"""
    return user_prompt.strip()


def build_paths(base_path: str):
    """根据路径规则生成各类输出文件名"""
    p = Path(base_path)
    stem = p.name.split(".nii")[0]
    base_dir = p.parent.as_posix()

    mni = f"{base_dir}/{stem}_mni.nii.gz"
    roi = f"{base_dir}/{stem}_roi_data.json"
    li = f"{base_dir}/{stem}_lateralization.json"
    ann = f"{base_dir}/{stem}_annotated.json"
    return mni, roi, li, ann


def make_example_lateralization():
    """例子 1：只做海马体侧化分析"""
    file_path = DEFAULT_NIFTI
    mni, roi, li, ann = build_paths(file_path)

    query = "请帮我计算这个静态脑图左右海马体的侧化指数。"
    insp = build_inspection_report(file_path)

    pipeline = [
        {
            "step": 1,
            "action": "inspect_data",
            "parameters": {"file_path": file_path},
            "output_var": "inspected_data",
        },
        {
            "step": 2,
            "action": "preprocess_standardize_space",
            "parameters": {
                "source_file": file_path,
                "output_path": mni,
            },
            "output_var": "mni_nii",
        },
        {
            "step": 3,
            "action": "parcellate_and_extract",
            "parameters": {
                "source_file": mni,
                "atlas_name": "aal",
                "output_path": roi,
            },
            "output_var": "roi_json",
        },
        {
            "step": 4,
            "action": "calculate_lateralization",
            "parameters": {
                "source_file": roi,
                "roi_name": "Hippocampus",
                "output_path": li,
            },
            "output_var": "lateralization_result",
        },
        {
            "step": 5,
            "action": "generate_report",
            "parameters": {
                # 传变量名，由 executer 在 context 里拿真正结果
                "data": "lateralization_result",
            },
            "output_var": "final_report",
        },
    ]

    return {
        "name": "hippocampus_lateralization_only",
        "query": query,
        "inspection_report": insp,
        "assistant_pipeline": {"pipeline": pipeline},
    }


def make_example_auto_annotate():
    """例子 2：只做自动图谱匹配与注释"""
    file_path = DEFAULT_NIFTI
    mni, roi, li, ann = build_paths(file_path)

    query = "请对这个静态脑图做自动图谱匹配与功能注释。"
    insp = build_inspection_report(file_path)

    pipeline = [
        {
            "step": 1,
            "action": "inspect_data",
            "parameters": {"file_path": file_path},
            "output_var": "inspected_data",
        },
        {
            "step": 2,
            "action": "preprocess_standardize_space",
            "parameters": {
                "source_file": file_path,
                "output_path": mni,
            },
            "output_var": "mni_nii",
        },
        {
            "step": 3,
            "action": "parcellate_and_extract",
            "parameters": {
                "source_file": mni,
                "atlas_name": "aal",
                "output_path": roi,
            },
            "output_var": "roi_json",
        },
        {
            "step": 4,
            "action": "auto_annotate_static_map",
            "parameters": {
                "source_file": mni,
                "atlas_name": "aal",
                "threshold": None,
                "top_k": 10,
                "output_path": ann,
            },
            "output_var": "annotated_result",
        },
        {
            "step": 5,
            "action": "generate_report",
            "parameters": {
                "data": "annotated_result",
            },
            "output_var": "final_report",
        },
    ]

    return {
        "name": "auto_annotation_only",
        "query": query,
        "inspection_report": insp,
        "assistant_pipeline": {"pipeline": pipeline},
    }


def make_example_small_world():
    """例子 3：只做小世界性，不要侧化/自动注释（示意）"""
    file_path = DEFAULT_NIFTI
    insp = build_inspection_report(file_path)

    # 这里 pipeline 里用到的 action 需要和你 toolbox 里已有的一致
    # 假设你后面补齐：load_connectivity_matrix -> threshold_matrix -> compute_graph_metrics
    pipeline = [
        {
            "step": 1,
            "action": "inspect_data",
            "parameters": {"file_path": file_path},
            "output_var": "inspected_data",
        },
        {
            "step": 2,
            "action": "load_connectivity_matrix",
            "parameters": {
                "file": file_path
            },
            "output_var": "conn_matrix",
        },
        {
            "step": 3,
            "action": "threshold_matrix",
            "parameters": {
                "matrix": "conn_matrix",
                "threshold": 0.2
            },
            "output_var": "thresholded_matrix",
        },
        {
            "step": 4,
            "action": "compute_graph_metrics",
            "parameters": {
                "matrix": "thresholded_matrix"
            },
            "output_var": "graph_metrics",
        },
        {
            "step": 5,
            "action": "generate_report",
            "parameters": {
                "data": "graph_metrics"
            },
            "output_var": "final_report",
        },
    ]

    query = "请基于这个功能连接矩阵计算图论指标，特别是小世界性（sigma）。"

    return {
        "name": "small_world_only",
        "query": query,
        "inspection_report": insp,
        "assistant_pipeline": {"pipeline": pipeline},
    }


def main():
    examples = [
        make_example_lateralization(),
        make_example_auto_annotate(),
        make_example_small_world(),
        # 你可以在这里继续 append 更多变体：
        # - 不同 ROI（杏仁核、丘脑……）
        # - 不同语言表述（英文 lateralization / LI 等）
        # - 同时要侧化 + 注释的组合任务
    ]

    with OUT_PATH.open("w", encoding="utf-8") as f:
        for ex in examples:
            user_prompt = build_user_prompt(ex["query"], ex["inspection_report"])
            record = {
                "messages": [
                    {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                    {
                        "role": "assistant",
                        # 务必是纯 JSON 字符串
                        "content": json.dumps(ex["assistant_pipeline"], ensure_ascii=False),
                    },
                ],
                "meta": {
                    "name": ex["name"]
                },
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"✅ 写入 {len(examples)} 条样本到 {OUT_PATH}")


if __name__ == "__main__":
    main()
