# scripts/build_aal_annotations.py

import os
import json
from collections import OrderedDict

from nilearn import datasets
import nibabel as nib

from openai import OpenAI

# ==== 1. 配置你的本地 vLLM / Qwen3-Instruct ====
VLLM_API_URL = "http://localhost:8001/v1"
VLLM_API_KEY = "EMPTY"
MODEL_NAME = "Qwen3-30B-A3B-Instruct-2507"  # 和你 vllm serve 的 served-model-name 保持一致

client = OpenAI(
    api_key=VLLM_API_KEY,
    base_url=VLLM_API_URL,
)

# ==== 2. 和 toolbox 里保持一致的 label 解析逻辑 ====
def parse_base_label(label_str: str):
    s = str(label_str)
    base = s
    lower = s.lower().strip()

    # 去侧别
    for token in [
        "_L", "_R", "-L", "-R",
        " left", " right",
        "_LH", "_RH", "-LH", "-RH",
        " Left", " Right",
    ]:
        if base.endswith(token):
            base = base[:-len(token)]
            base = base.strip(" _-")
            break

    if not base:
        base = s
    return base

# ==== 3. 调模型，生成中文解释 ====
def ask_qwen_for_desc(region_name: str) -> str:
    """
    给 Qwen 提一个相对稳定的指令，让它用一两句中文解释这个脑区。
    """
    system_prompt = (
        "你是一个脑科学助理。"
        "请用简明、专业但通俗的中文解释指定的脑区功能。"
        "回答限制在 2 句中文内，不要列举文献，不要使用 Markdown，只输出文字。"
    )

    user_prompt = (
        f"脑区名称：{region_name}\n\n"
        "请用 1-2 句中文简要说明该脑区在功能或认知中的主要作用。"
        "如果这个名字太模糊或不是标准脑区名称，也请尽量给出合理的推测性说明。"
    )

    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=256,
    )

    content = resp.choices[0].message.content.strip()
    return content

def main(output_json_path: str):
    # ==== 4. 读取 AAL label ====
    aal = datasets.fetch_atlas_aal()
    labels = aal.labels

    base_labels = OrderedDict()
    for raw_label in labels:
        if isinstance(raw_label, bytes):
            raw_label = raw_label.decode("utf-8")
        raw_label = str(raw_label)

        base = parse_base_label(raw_label)
        if base and base not in base_labels:
            base_labels[base] = None  # 占位

    print(f"检测到去重后的 base label 数量: {len(base_labels)}")

    # ==== 5. 逐个询问 Qwen ====
    annotations = {}
    for base in base_labels.keys():
        print(f"🔍 生成注释: {base} ...")
        desc_zh = ask_qwen_for_desc(base)
        annotations[base] = {
            "zh": desc_zh
        }

    # ==== 6. 存成 JSON ====
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(annotations, f, ensure_ascii=False, indent=2)

    print(f"✅ 注释字典已保存到: {output_json_path}")

if __name__ == "__main__":
    # 例如放到 app/resources/aall_annotations_zh.json
    out_path = os.path.join(
        os.path.dirname(__file__),
        "..",
        "resources",
        "aal_annotations_zh.json"
    )
    out_path = os.path.abspath(out_path)
    main(out_path)
