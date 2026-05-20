# app/agents/executer.py
import traceback
import json
import asyncio
import time
from app.core.toolbox import toolbox
from app.core.utils import resolve_step_args 
from app.agents.evaluator import evaluator_agent


def _should_retry_without_source_file(err: TypeError) -> bool:
    msg = str(err)
    return (
        "unexpected keyword argument 'source_file'" in msg
        or "got an unexpected keyword argument 'source_file'" in msg
        or "multiple values for argument 'source_file'" in msg
    )

async def executer_agent(plan_json, file_path):
    """
    生成器函数：流式执行步骤，实时返回日志。
    修复了 Context 变量替换被覆盖的问题，并整合了自动路径寻址。
    """
    print("⚙️ [Executer] Stream Starting...")
    yield {"type": "executer_log", "content": "⚙️ [Executer] Stream Starting..."}
    
    # 1. 重置日志，确保不包含上一次请求的残留
    toolbox.trace_log = [] 
    
    # 初始化上下文
    context = {"uploaded_image": file_path}
    run_start_ts = time.time()
    
    # 👉 新增：用于记录“最后一个输出”和“最后一个核心输出”
    last_output_key = None          # 任意 action 的最后输出
    last_core_output_key = None     # 排除 generate_* 这类纯展示 action
    
    try:
        pipeline = plan_json.get("pipeline", [])
        direct_response = plan_json.get("direct_response")

        # --- 情况 A: 如果 Pipeline 为空，但有直接回复 ---
        if not pipeline:
            if direct_response:
                yield {"type": "executer_log", "content": "💡 " + direct_response}
                yield {"type": "executer_finish", "final_results": {"answer": direct_response}}
            else:
                yield {"type": "executer_log", "content": "🤔 Planner 没有生成任何执行步骤。"}
            return

        # --- 情况 B: 遍历执行 Pipeline ---
        for step in pipeline:
            action = step['action']
            # 获取原始参数
            original_params = step.get('parameters', {})
            output_var = step.get('output_var')
            
            # 实时推送当前正在做的步骤日志
            log_msg = f"Step {step['step']}: {action}..."
            yield {"type": "executer_log", "content": log_msg}
            print(log_msg)
            step_start_ts = time.time()
            
            # =========================================================
            # 核心逻辑：参数准备三步走
            # =========================================================
            
            real_args = {}
            
            # 1. 优先尝试从 Context 中获取变量 (Memory Linking)
            for k, v in original_params.items():
                if isinstance(v, str) and v in context:
                    real_args[k] = context[v]
                else:
                    real_args[k] = v
            
            # 2. 其次尝试解析文件路径 (Path Resolution)
            try:
                resolved_args = resolve_step_args(real_args)
                # 打印路径修正日志 (仅当路径发生变化时)
                for k, v in resolved_args.items():
                    if isinstance(v, str) and real_args.get(k) != v:
                        msg = f"🔄 [Executer] Path resolved: '{real_args[k]}' -> '{v}'"
                        print(msg)
                        yield {"type": "executer_log", "content": msg}
                real_args = resolved_args
            except Exception as e:
                msg = f"⚠️ [Executer] Path resolution warning: {e}"
                print(msg)
                yield {"type": "executer_log", "content": msg}

            # 3. 保持原有的 source_file 注入逻辑 (更严格：只对特定动作自动注入)
            NEED_UPLOAD_SOURCE = {
                "inspect_data",
                "preprocess_standardize_space",
                "parcellate_and_extract",   # 这里一般用的是预处理后的 MNI NIfTI
                "parcellate_brain",
            }

            if 'source_file' not in real_args and 'uploaded_image' in context:
                real_args['source_file'] = context['uploaded_image']
            
            if hasattr(toolbox, action):
                func = getattr(toolbox, action)

                try:
                    if action == "generate_report":
                        real_args["_context"] = context
                        real_args["_trace_log"] = toolbox.trace_log
                        real_args["_run_start_ts"] = run_start_ts

                    if action == "preprocess_standardize_space":
                        last_ants_stage = None
                        last_ants_level = None
                        last_ants_progress = -1
                        last_heartbeat_ts = time.time()
                        last_progress_ts = time.time()
                        progress_queue = asyncio.Queue()

                        def progress_cb(payload):
                            try:
                                loop = asyncio.get_running_loop()
                                loop.call_soon_threadsafe(progress_queue.put_nowait, payload)
                            except RuntimeError:
                                try:
                                    progress_queue.put_nowait(payload)
                                except Exception:
                                    pass

                        real_args["_progress_cb"] = progress_cb
                        task = asyncio.create_task(asyncio.to_thread(func, **real_args))
                        while True:
                            try:
                                payload = progress_queue.get_nowait()
                                yield {"type": "ants_progress", "payload": payload}
                                # Throttle verbose log output from ANTs progress.
                                stage = payload.get("stage")
                                level = payload.get("level")
                                progress = payload.get("overall_progress")
                                if progress is None:
                                    progress = payload.get("progress")
                                if stage and (stage != last_ants_stage or level != last_ants_level):
                                    # Mark previous stage as completed when stage switches.
                                    if stage != last_ants_stage and last_ants_stage:
                                        prev_cn = {
                                            "Rigid": "刚体配准（Rigid）",
                                            "Affine": "仿射配准（Affine）",
                                            "SyN": "非线性配准（SyN）",
                                        }.get(last_ants_stage, last_ants_stage)
                                        yield {"type": "executer_log", "content": f"✔ {prev_cn}"}

                                    last_ants_stage = stage
                                    last_ants_level = level
                                    stage_cn = {
                                        "Rigid": "刚体配准（Rigid）",
                                        "Affine": "仿射配准（Affine）",
                                        "SyN": "非线性配准（SyN）",
                                    }.get(stage, stage)
                                    if stage == "SyN":
                                        msg = f"⏳ {stage_cn}：进行中（精细调整）"
                                    else:
                                        msg = f"⏳ {stage_cn}：进行中"
                                    yield {"type": "executer_log", "content": msg}
                                if isinstance(progress, (int, float)) and progress >= 0:
                                    if progress - last_ants_progress >= 5 or progress >= 100:
                                        last_ants_progress = progress
                                        stage_cn = {
                                            "Rigid": "刚体配准（Rigid）",
                                            "Affine": "仿射配准（Affine）",
                                            "SyN": "非线性配准（SyN）",
                                        }.get(stage, stage or "配准")
                                        yield {"type": "executer_log", "content": f"⏳ {stage_cn} {int(progress)}%"}
                                        last_progress_ts = time.time()
                            except asyncio.QueueEmpty:
                                pass

                            now = time.time()
                            if now - last_heartbeat_ts >= 15:
                                last_heartbeat_ts = now
                                if now - last_progress_ts >= 30:
                                    yield {"type": "executer_log", "content": "⏱ [ANTs] 配准中（当前未输出迭代进度）"}
                                else:
                                    yield {"type": "executer_log", "content": "⏱ [ANTs] 配准中..."}

                            if task.done():
                                result = task.result()
                                break
                            await asyncio.sleep(0.2)
                    else:
                        result = func(**real_args)
                                    
                    if action in ("parcellate_and_extract", "auto_annotate_static_map"):
                        if "atlas_name" in real_args and real_args["atlas_name"]:
                            context["_atlas_name_used"] = str(real_args["atlas_name"])

                    # ====== [ADD] push roi_update for frontend highlight ======
                    try:
                        atlas_used = context.get("_atlas_name_used", "aal")

                        # 1) 侧化：根据 roi_name 找 AAL 的 L/R id
                        if action == "calculate_lateralization":
                            roi_name = real_args.get("roi_name")
                            regions = toolbox.aal_find_lr_ids(roi_name) if atlas_used.lower() == "aal" else []
                            if regions:
                                yield {
                                    "type": "roi_update",
                                    "payload": {
                                        "atlas": "aal",
                                        "regions": regions,  # [{id,name}, {id,name}]
                                    },
                                }

                        # 2) 自动注释：标红 top_rois
                        if action == "auto_annotate_static_map" and isinstance(result, dict):
                            top = result.get("top_rois") or []
                            # 取前 10 个避免太多
                            regions = [{"id": int(x["roi_id"]), "name": x.get("label", f"ROI_{x['roi_id']}")} for x in top[:10] if "roi_id" in x]
                            if regions:
                                yield {
                                    "type": "roi_update",
                                    "payload": {
                                        "atlas": (result.get("atlas_used") or atlas_used or "aal").lower(),
                                        "regions": regions,
                                    },
                                }
                    except Exception as e:
                        # 不要因为标红失败影响主流程
                        yield {"type": "executer_log", "content": f"⚠️ roi_update skipped: {e}"}

                except TypeError as e:
                    if 'source_file' in real_args and _should_retry_without_source_file(e):
                        msg = f"⚠️ [Executer] TypeError encountered, retrying without 'source_file'. Error: {e}"
                        print(msg)
                        yield {"type": "executer_log", "content": msg}
                        del real_args['source_file']
                        if action == "preprocess_standardize_space":
                            progress_queue = asyncio.Queue()

                            def progress_cb(payload):
                                try:
                                    loop = asyncio.get_running_loop()
                                    loop.call_soon_threadsafe(progress_queue.put_nowait, payload)
                                except RuntimeError:
                                    try:
                                        progress_queue.put_nowait(payload)
                                    except Exception:
                                        pass

                            real_args["_progress_cb"] = progress_cb
                            task = asyncio.create_task(asyncio.to_thread(func, **real_args))
                            while True:
                                try:
                                    payload = progress_queue.get_nowait()
                                    yield {"type": "ants_progress", "payload": payload}
                                except asyncio.QueueEmpty:
                                    pass

                                if task.done():
                                    result = task.result()
                                    break
                                await asyncio.sleep(0.2)
                        else:
                            result = func(**real_args)
                    else:
                        raise e

                # ===== 保存结果到上下文（保持你原有的行为） =====
                if output_var:
                    save_key = output_var
                    context[save_key] = result
                    msg = f"💾 [Executer] Result saved to variable: {save_key}"
                    print(msg)
                    yield {"type": "executer_log", "content": msg}
                else:
                    save_key = f"step{step['step']}_{action}"
                    context[save_key] = result
                    msg = f"💾 [Executer] Auto-saved result to variable: {save_key}"
                    print(msg)
                    yield {"type": "executer_log", "content": msg}

                step_dur = round(time.time() - step_start_ts, 3)
                yield {"type": "executer_log", "content": f"⏱ Step {step['step']} completed in {step_dur}s"}

                # ✅ 如果是空间标准化，通知前端加载 MNI 输出
                try:
                    if action == "preprocess_standardize_space" and isinstance(result, str):
                        from pathlib import Path
                        mni_name = Path(result).name
                        yield {
                            "type": "mni_update",
                            "payload": {
                                "mni_path": result,
                                "mni_url": f"/preview/{mni_name}",
                            },
                        }
                except Exception as e:
                    yield {"type": "executer_log", "content": f"⚠️ mni_update skipped: {e}"}

                # ===== 通用主结果注册逻辑（不关心是哪一个 action） =====
                if isinstance(result, dict) and result.get("_primary") is True:
                    # 拷贝一份，去掉内部标记，避免前端看到这个私有字段
                    primary = dict(result)
                    primary.pop("_primary", None)
                    context["primary_result"] = primary
                    context["primary_result_key"] = save_key
                    msg = f"⭐ [Executer] Registered primary_result from step {step['step']} ({action}) → key='{save_key}'"
                    print(msg)
                    yield {"type": "executer_log", "content": msg}
                    last_output_key = save_key
                    # 把不以 generate_ 开头的 action 视为“核心计算步骤”
                    if not action.startswith("generate_"):
                        last_core_output_key = save_key
                    if action in ("gene_expression_map", "receptor_gene_colocalization"):
                        gene_url = result.get("gene_map_url")
                        if gene_url:
                            yield {
                                "type": "gene_map_update",
                                "payload": {
                                    "map_url": gene_url,
                                    "genes": result.get("genes") or [],
                                },
                            }
                # ===== ✅ 新增：把 ROI 标红信息发给前端（roi_update）=====
                try:
                    if action == "calculate_lateralization":
                        roi_name = real_args.get("roi_name") or result.get("target_roi")
                        if roi_name:
                            # 用 AAL 找 L/R id
                            l_id, r_id, l_lab, r_lab = toolbox.aal_find_lr_ids(roi_name)

                            # 生成 mask 文件
                            import os
                            from pathlib import Path

                            # output 放到 temp_data 下，文件名尽量稳定
                            mask_name = f"{Path(file_path).stem}_{roi_name}_mask.nii.gz".replace(" ", "_")
                            mask_path = os.path.join("temp_data", mask_name)

                            toolbox.build_aal_roi_mask_nifti([l_id, r_id], mask_path)

                            # 让前端用 URL 加载
                            mask_url = f"/temp_data/{Path(mask_path).name}"

                            yield {
                                "type": "roi_update",
                                "roi_name": roi_name,
                                "mask_url": mask_url,
                            }
                except Exception as e:
                    yield {"type": "executer_log", "content": f"⚠️ roi_update skipped: {e}"}

            else:
                error_msg = f"⚠️ Action '{action}' not found in toolbox."
                print(error_msg)
                yield {"type": "executer_log", "content": error_msg}
        
        # =========================================================
        # 循环结束后：Evaluator 集成逻辑 (已增强)
        # =========================================================
    
        msg = "🔎 [Executer] Calling Evaluator..."
        print("\n" + msg)
        yield {"type": "executer_log", "content": msg}
        # 1. 运行评估器
        insights = evaluator_agent(toolbox.trace_log)
        print(f"💡 [Debug] Insights generated: {len(insights)}")
        
        # 2. 将评估结果注入到 structured_trace 中
        final_trace = []
        for step in toolbox.trace_log:
            step_name = step.get('step', '')
            
            # --- 增强匹配逻辑 ---
            # 不仅匹配精确名称，也允许忽略大小写匹配，确保前端能拿到数据
            matched_insights = []
            for i in insights:
                target = i.get('target_step', '')
                if target == step_name:
                    matched_insights.append(i)
                elif target.lower() == step_name.lower(): # 容错匹配
                    matched_insights.append(i)
            
            # 创建一个新的 step 对象，包含 insights
            new_step = step.copy()
            if matched_insights:
                # 去重（防止大小写重复匹配）
                unique_insights = []
                seen = set()
                for mi in matched_insights:
                    sig = mi.get('message')
                    if sig not in seen:
                        unique_insights.append(mi)
                        seen.add(sig)
                
                new_step['insights'] = unique_insights
                print(f"🔗 [Merge] Attached {len(unique_insights)} insights to step '{step_name}'")

            final_trace.append(new_step)

        # 3. 返回最终结果
        yield {
            "type": "executer_finish",
            "final_results": context,
            "structured_trace": final_trace 
        }

    except Exception as e:
        traceback.print_exc()
        yield {"type": "error", "message": str(e)}
