# scripts/build_schaefer_100_7net_annotations.py
import os
import json
from collections import OrderedDict

from nilearn import datasets
from openai import OpenAI

# ==== 1. 配置你的本地 vLLM / Qwen3-Instruct ====
VLLM_API_URL = "http://localhost:8001/v1"   # 按需修改
VLLM_API_KEY = "EMPTY"                      # 按需修改
MODEL_NAME = "Qwen3-30B-A3B-Instruct-2507"  # 和你 vllm serve 的名字一致

client = OpenAI(
    api_key=VLLM_API_KEY,
    base_url=VLLM_API_URL,
)


def load_existing_annotations(path: str):
    """
    如果已经有一部分注释，就加载进来，只补缺的那部分，避免浪费 token。
    """
    if not os.path.exists(path):
        print(f"[INFO] No existing annotation file at: {path}")
        return {}

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict):
        print(f"[INFO] Loaded existing annotations: {len(data)} entries")
        return data

    # 极端情况：之前存成了 list，就简单转成 dict
    if isinstance(data, list):
        tmp = {}
        for item in data:
            if isinstance(item, dict):
                key = item.get("label") or item.get("name") or item.get("id")
                if key is not None:
                    tmp[str(key)] = item
        print(f"[INFO] Loaded legacy list annotations, converted to dict: {len(tmp)} entries")
        return tmp

    print("[WARN] Unknown existing annotation format, ignoring.")
    return {}


# ==== 2. 调模型，生成中文解释 ====
def ask_qwen_for_desc(label_str: str) -> str:
    """
    给 Qwen 一条提示，让它为 Schaefer 100 7Networks 的某个 label
    生成 1–2 句中文功能解释。
    """
    # label 例子：
    #  - 7Networks_LH_Vis_1
    #  - 7Networks_RH_Default_pCunPCC_2
    #
    # 可以稍微做一点“可读化”，但不用太激进，避免和 toolbox 里的 key 对不上。
    nice_name = (
        label_str.replace("7Networks_", "")
                 .replace("LH_", "左半球 ")
                 .replace("RH_", "右半球 ")
    )

    system_prompt = (
        "你是一个脑科学助理，熟悉功能脑成像、静息态网络和 "
        "Schaefer 2018 7-network 皮层分区。"
        "请用简明、专业但通俗的中文解释给定脑区的大致功能。"
        "回答限制在 1-2 句中文内，不要输出列表或 Markdown，只输出纯文本。"
    )

    user_prompt = (
        f"这是 Schaefer 2018 7-network parcellation 中的一个皮层脑区标签：\n"
        f"  {label_str}\n"
        f"可读化名称（仅供你理解）：{nice_name}\n\n"
        "请用 1-2 句简洁的中文，概括该脑区在认知或功能上的主要作用。"
        "如果名字只表示某个网络中的子区（例如 Vis、SomMot、Default 等），"
        "也可以给出该网络典型功能 + 该子区可能偏重的加工类型。"
    )

    resp = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.4,
        max_tokens=256,
    )

    content = resp.choices[0].message.content.strip()
    return content


def main(output_json_path: str):
    # ==== 3. 读取 Schaefer 100 7Networks 的 label 列表 ====
    print("[INFO] Fetching Schaefer 2018 (100 ROIs, 7 networks)...")
    dataset = datasets.fetch_atlas_schaefer_2018(n_rois=100)
    raw_labels = dataset.labels

    # label 示例为 b'7Networks_LH_Vis_1'，统一转成 str
    labels = []
    for raw in raw_labels:
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        labels.append(str(raw))

    # 保持顺序，方便 debug
    labels = list(OrderedDict.fromkeys(labels))
    print(f"[INFO] Detected {len(labels)} Schaefer labels.")

    # ==== 4. 载入已有注释，只补缺的部分 ====
    annotations = load_existing_annotations(output_json_path)

    # ==== 5. 遍历所有 label，逐个生成 zh 描述 ====
    updated_count = 0
    for label in labels:
        # 如果已经有了 zh 描述，就跳过
        if label in annotations and isinstance(annotations[label], dict):
            if annotations[label].get("zh"):
                print(f"[SKIP] {label} 已有注释，跳过。")
                continue

        print(f"🔍 生成注释: {label} ...")
        desc_zh = ask_qwen_for_desc(label)

        # 统一结构：{ "zh": "...", "en": null (预留) }
        old_entry = annotations.get(label, {}) if isinstance(annotations.get(label), dict) else {}
        old_entry["zh"] = desc_zh
        # 预留 en 字段（你以后想加英文就好加）
        if "en" not in old_entry:
            old_entry["en"] = None

        annotations[label] = old_entry
        updated_count += 1

    print(f"[INFO] New / updated annotations: {updated_count}")

    # ==== 6. 保存成 JSON ====
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(annotations, f, ensure_ascii=False, indent=2)

    print(f"✅ Schaefer 注释字典已保存到: {output_json_path}")
    print(f"✅ 总条目数: {len(annotations)}")


if __name__ == "__main__":
    # 按你的工程结构调整路径：
    # 确保这个路径和 app.config 里的 SCHAEFER_100_7NET_ANNOTATIONS 一致
    THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    OUTPUT_JSON_PATH = os.path.abspath(
        os.path.join(THIS_DIR, "..", "resources", "schaefer_annotations_zh.json")
    )

    main(OUTPUT_JSON_PATH)
