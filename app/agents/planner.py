import traceback
import json
from app.config import client, MODEL_NAME
from app.core.utils import extract_json_robust
from app.core.prompts import PLANNER_SYSTEM_PROMPT

def planner_agent(query: str, filename: str):
    """
    生成器函数：智能锁定 JSON 起始位置，过滤掉前置思考文本。
    """
    prompt = f"Query: {query}\nFile: {filename}"
    print("🧠 [Planner] Stream Starting...")
    
    full_content = ""
    json_started = False 
    brace_stack = 0  # 用于简单的括号匹配计数，防止中途断掉
    
    try:
        # 1. 开启 json_object 模式 (如果模型支持，如 GPT-4/DeepSeek/Qwen)
        # 这会强制模型只输出合法的 JSON，极大减少废话
        stream = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": PLANNER_SYSTEM_PROMPT}, 
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=4096,
            stream=True,
            response_format={"type": "json_object"} # 关键设置！
        )

        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if not delta: continue
            
            full_content += delta
            
            # --- 智能过滤逻辑 ---
            
            if not json_started:
                # 寻找第一个 '{'
                start_idx = delta.find('{')
                if start_idx != -1:
                    json_started = True
                    brace_stack += delta.count('{') - delta.count('}')
                    
                    # 从 '{' 开始截取并输出
                    valid_part = delta[start_idx:]
                    yield {"type": "planner_chunk", "content": valid_part}
                else:
                    # 在找到 '{' 之前的所有内容都被视为废话（思考过程），直接丢弃
                    continue
            else:
                # JSON 已开始，直接输出
                brace_stack += delta.count('{') - delta.count('}')
                yield {"type": "planner_chunk", "content": delta}

        # --- 结束处理 ---
        print(f"\n🔍 [Debug] Full Content Len: {len(full_content)}")
        
        # 提取最终 JSON
        plan_json = extract_json_robust(full_content)
        
        if plan_json:
            yield {"type": "planner_finish", "plan": plan_json}
        else:
            print("❌ [Planner Error] Raw output:", full_content)
            # 尝试最后的救赎：如果因为某种原因没提取到，手动清理一下再试
            try:
                # 找到第一个 { 和最后一个 }
                start = full_content.find('{')
                end = full_content.rfind('}') + 1
                if start != -1 and end != -1:
                    pure_json_str = full_content[start:end]
                    plan_json = json.loads(pure_json_str)
                    yield {"type": "planner_finish", "plan": plan_json}
                else:
                    raise ValueError("No JSON braces found")
            except:
                yield {"type": "error", "message": "Failed to generate valid JSON plan. Model output format invalid."}

    except Exception as e:
        traceback.print_exc()
        yield {"type": "error", "message": str(e)}