# app/agents/executer.py
import traceback
from app.core.toolbox import toolbox
from app.core.utils import resolve_step_args 

def executer_agent(plan_json, file_path):
    """
    生成器函数：流式执行步骤，实时返回日志。
    修复了 Context 变量替换被覆盖的问题，并整合了自动路径寻址。
    """
    print("⚙️ [Executer] Stream Starting...")
    # 确保 toolbox 引用正确，这里假设 toolbox 是全局或外部可访问对象
    # 如果 toolbox 是通过参数传入或 import 的，请保持原样
    toolbox.trace_log = [] 
    
    # 初始化上下文
    context = {"uploaded_image": file_path}
    
    try:
        if "pipeline" not in plan_json:
            yield {"type": "error", "message": "Invalid plan: No pipeline"}
            return

        for step in plan_json["pipeline"]:
            action = step['action']
            # 获取原始参数
            original_params = step.get('parameters', {})
            output_var = step.get('output_var')
            
            # 实时推送当前正在做的步骤日志
            log_msg = f"Step {step['step']}: {action}..."
            yield {"type": "executer_log", "content": log_msg}
            print(log_msg)
            
            # =========================================================
            # 核心修复逻辑：参数准备三步走
            # =========================================================
            
            real_args = {}
            
            # 1. 优先尝试从 Context 中获取变量 (Memory Linking)
            # 解决 numpy 报错问题：将 "conn_matrix" 字符串替换为实际的 Array 对象
            for k, v in original_params.items():
                if isinstance(v, str) and v in context:
                    real_args[k] = context[v]
                    # print(f"🔗 [Executer] Linked param '{k}' to memory variable")
                else:
                    real_args[k] = v
            
            # 2. 其次尝试解析文件路径 (Path Resolution)
            # 解决 FileNotFoundError：将 "file.nii" 替换为 "temp_data/file.nii"
            # 注意：resolve_step_args 内部会忽略非字符串对象，所以不会破坏上面的 Numpy Array
            try:
                resolved_args = resolve_step_args(real_args)
                
                # 打印路径修正日志 (仅当路径发生变化时)
                for k, v in resolved_args.items():
                    if isinstance(v, str) and real_args.get(k) != v:
                        print(f"🔄 [Executer] Path resolved: '{real_args[k]}' -> '{v}'")
                
                real_args = resolved_args
            except Exception as e:
                print(f"⚠️ [Executer] Path resolution warning: {e}")

            # 3. 保持原有的 source_file 注入逻辑 (Legacy Support)
            if 'source_file' not in real_args and 'uploaded_image' in context:
                real_args['source_file'] = context['uploaded_image']
            
            # =========================================================
            # 执行部分
            # =========================================================
            
            if hasattr(toolbox, action):
                func = getattr(toolbox, action)
                
                try:
                    # 第一次尝试执行
                    result = func(**real_args)
                except TypeError as e:
                    # 如果报错多余参数，尝试移除 source_file 重试 (原代码逻辑)
                    if 'source_file' in real_args:
                        print(f"⚠️ [Executer] TypeError encountered, retrying without 'source_file'. Error: {e}")
                        del real_args['source_file']
                        result = func(**real_args)
                    else:
                        raise e  # 无法处理的 TypeError，向上抛出
                
                # 保存结果到上下文
                if output_var:
                    context[output_var] = result
                    print(f"💾 [Executer] Result saved to variable: {output_var}")
            else:
                error_msg = f"⚠️ Action '{action}' not found in toolbox."
                print(error_msg)
                yield {"type": "executer_log", "content": error_msg}
        
        # 全部执行完毕，返回最终结果
        yield {
            "type": "executer_finish",
            "final_results": context,
            "structured_trace": toolbox.trace_log
        }

    except Exception as e:
        traceback.print_exc()
        yield {"type": "error", "message": str(e)}