import traceback
import json
from app.config import client, PLANNER_MODEL_NAME, MODEL_CONFIG
from app.core.utils import extract_json_robust
from app.core.prompts import PLANNER_SYSTEM_PROMPT
from app.config import MODEL_CONFIG

PLANNER_MODEL = PLANNER_MODEL_NAME

# 如果以后你想用一个专门的“JSON 清洗模型”，可以单独配一个名字；
# 现在先复用同一个 LoRA 模型
JSON_FIX_MODEL_NAME = PLANNER_MODEL


async def _fix_json_with_llm(raw_text: str):
    """
    使用第二次 LLM 调用，把上游 Planner 的混合输出清洗成【严格合法的 JSON 对象】。
    - 默认用 JSON_FIX_MODEL_NAME（现在等于 MODEL_NAME，你可以在上面改成别的模型）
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

        # 注意：如果你把 JSON_FIX_MODEL_NAME 换成了一个支持 json_object 的模型，这里会更稳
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
        # 这里期待 fixed_content 已经是一个干净的 JSON 字符串
        return json.loads(fixed_content)
    except Exception as e:
        print("❌ [_fix_json_with_llm] JSON 修复失败:", repr(e))
        return None


async def _parse_plan_from_text(full_content: str):
    """
    尝试从 Planner 的原始输出中解析出 plan JSON。
    解析策略（从强到弱）：
    1. 直接 json.loads(full_content)
    2. 使用你原来的 extract_json_robust(full_content)
    3. 截取第一个 '{' 到最后一个 '}' 再 json.loads
    4. 调用第二次 LLM (_fix_json_with_llm) 做 JSON 清洗
    全部失败则返回 None
    """
    # 1. 直接解析：在 response_format={"type":"json_object"} 生效时，大多数情况能成功
    try:
        return json.loads(full_content)
    except Exception:
        pass

    # 2. 使用你之前的鲁棒提取函数
    try:
        plan_json = extract_json_robust(full_content)
        if plan_json:
            return plan_json
    except Exception as e:
        print("⚠️ [Planner] extract_json_robust 解析失败:", repr(e))

    # 3. 简单的“大括号截取”
    try:
        start = full_content.find('{')
        end = full_content.rfind('}')
        if start != -1 and end != -1 and end > start:
            pure_json_str = full_content[start : end + 1]
            return json.loads(pure_json_str)
    except Exception as e:
        print("⚠️ [Planner] 花括号截取解析失败:", repr(e))

    # 4. 最后的兜底：再调用一次 LLM 作为 JSON 清洗器
    print("🧹 [Planner] 尝试使用第二次 LLM 调用修复 JSON ...")
    plan_json = await _fix_json_with_llm(full_content)
    if plan_json is not None:
        return plan_json

    # 全部失败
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

    # 安全余量：固定值 + 百分比（两者取大）
    base_margin = 200
    percent_margin = int(max_context * 0.10)  # 10%
    safety_margin = max(base_margin, percent_margin)

    # 还能留给输出的上限
    remaining = max_context - input_tokens_est - safety_margin

    if remaining <= 0:
        # 这里就别再瞎试了，直接告诉上层：prompt 太长
        raise ValueError(
            f"Prompt too long for {model_name}: "
            f"input≈{input_tokens_est}, remaining={remaining}, "
            f"max_context={max_context}, safety_margin={safety_margin}"
        )

    # 真正可用的输出上限 = min(你期望的, context 允许的)
    max_out = min(desired_output, remaining)

    # 再兜底一下不要太小
    if max_out < min_output:
        # 这里你可以选择：
        # 1) 抛错让上层截断 prompt
        # 2) 或者硬着头皮用一个比较小的值
        raise ValueError(
            f"Not enough room for minimum output: "
            f"input≈{input_tokens_est}, remaining={remaining}, "
            f"min_output={min_output}"
        )

    return max_out

async def planner_agent(query: str, inspection_report: dict):
    """
    接收 query 和 已经生成好的 inspection_report
    负责：
      1. 调用大模型生成规划 JSON（Streaming）
      2. 将规划过程增量推给前端 (planner_chunk)
      3. 在流结束后，使用多层兜底逻辑解析出 plan_json
      4. 把最终的 plan_json 通过 planner_finish 发送给前端
    """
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

    print("🧠 [Planner] Stream Starting...")

    full_content = ""
    json_started = False
    brace_stack = 0  # 目前仅用于调试统计，可以以后拓展为实时截断检测
    # ====== 动态裁剪 max_tokens，防止超过模型上下文 ======
    # vLLM 的 max_model_len 你现在是 4096
    MODEL_MAX_LEN = 4096

    def rough_token_count(text: str) -> int:
        # 不引入 tokenizer 依赖的粗略估计：英文≈4 chars/token，中文≈1.5 chars/token
        # 够用来做安全上限裁剪
        n_chars = len(text)
        return int(n_chars / 3)

    input_tokens_est = rough_token_count(PLANNER_SYSTEM_PROMPT + prompt)

    # 给输出留一点 buffer（避免估计偏差）
    safety_margin = 200
    max_tokens_safe = max(256, MODEL_MAX_LEN - input_tokens_est - safety_margin)

    MAX_OUT_TOKENS = compute_safe_max_output_tokens(
        model_name=PLANNER_MODEL,
        input_tokens_est=input_tokens_est,
        # 如果你想给 planner 单独设一个上限，可以在这儿传 desired_output
        # desired_output=2048,
    )

    print(f"[Planner] input_tokens_est={input_tokens_est}, MAX_OUT_TOKENS={MAX_OUT_TOKENS}")
    try:
        # 1. 开启 json_object 模式（Qwen Thinking 可能会部分忽略，但我们仍然保留这个参数）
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

            # 无论如何，full_content 始终累积【模型的完整输出原文】
            full_content += delta

            # ------- 流式输出给前端（planner_chunk） -------
            # 这部分逻辑保持你原来的行为：只把从第一个 “{” 之后的内容当作 JSON 片段推给前端
            if not json_started:
                start_idx = delta.find('{')
                if start_idx != -1:
                    json_started = True
                    brace_stack += delta.count('{') - delta.count('}')
                    valid_part = delta[start_idx:]
                    yield {"type": "planner_chunk", "content": valid_part}
                else:
                    # JSON 尚未开始，丢弃（通常是思考过程）
                    continue
            else:
                brace_stack += delta.count('{') - delta.count('}')
                yield {"type": "planner_chunk", "content": delta}

        # ------- 流结束：尝试解析 plan_json -------
        print(f"\n🔍 [Planner Debug] Full Content Len: {len(full_content)}")

        plan_json = await _parse_plan_from_text(full_content)

        if plan_json:
            # 保持原有字段名：planner_finish + plan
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
