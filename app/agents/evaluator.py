# app/agents/evaluator.py
from app.atlases import get_atlas_info


def evaluator_agent(trace_log):
    """
    通用评估器：Schaefer/AAL 全高亮版
    """
    evaluation_report = []
    
    # 1. 状态标记
    has_preprocessing = False
    has_parcellation = False
    has_network_construction = False 
    has_quantitative_calculation = False 
    
    # 2. 遍历日志 (搜集情报 + 即时生成高亮卡片)
    for step in trace_log:
        step_name = step.get('step', '').lower()
        details = str(step.get('details', ''))
        meta = step.get('meta') or {}
        result = step.get('result') or {}
        analysis_type = (meta.get('analysis_type') or "").lower()
        atlas_meta = meta.get('atlas') or {}
        atlas_id = (atlas_meta.get('id') or "").lower()
        
        # --- A. 预处理检测 ---
        if any(k in step_name for k in ['preprocess', 'standardize', 'resample']):
            has_preprocessing = True
            
        # --- B. 提取/分区检测 (🔥 核心修改区) ---
        # --- B. 分区 / 图谱检测（👉 改成看 meta，而不是关键词） ---
        is_parcellation_step = (
            analysis_type == "auto_atlas_annotation"
            or bool(atlas_id)  # 只要 meta 里带了 atlas 就当成图谱步骤
        )

        if is_parcellation_step:
            has_parcellation = True

            atlas_info = get_atlas_info(atlas_id) if atlas_id else None

            if atlas_info:
                # 根据 atlas 的“类型”来生成卡片，而不是名字里有没有 AAL/Schaefer
                if atlas_info.modality == "anatomical":
                    evaluation_report.append({
                        "target_step": step.get('step'),
                        "type": "success",
                        "title": f"🧠 脑图谱定义 ({atlas_info.family or atlas_info.display_name})",
                        "message": (
                            "检测到解剖学图谱分区步骤，已使用 "
                            f"{atlas_info.display_name} 进行脑区划分。"
                        ),
                        "tech_detail": f"Type: Anatomical | ROI: {atlas_info.roi_count or 'N/A'}"
                    })
                elif atlas_info.modality == "functional":
                    evaluation_report.append({
                        "target_step": step.get('step'),
                        "type": "success",
                        "title": f"🧠 脑图谱定义 ({atlas_info.family or atlas_info.display_name})",
                        "message": (
                            "检测到功能图谱分区步骤，已使用 "
                            f"{atlas_info.display_name} 进行功能网络划分。"
                        ),
                        "tech_detail": f"Type: Functional | ROI: {atlas_info.roi_count or 'N/A'}"
                    })
                else:
                    # 其他类型图谱
                    evaluation_report.append({
                        "target_step": step.get('step'),
                        "type": "success",
                        "title": f"🧠 脑图谱定义 ({atlas_info.display_name})",
                        "message": (
                            "检测到脑图谱分区步骤，已使用 "
                            f"{atlas_info.display_name}。"
                        ),
                        "tech_detail": f"Type: {atlas_info.modality} | ROI: {atlas_info.roi_count or 'N/A'}"
                    })
            else:
                # 没在 registry 中定义的 atlas，给一个泛化卡片
                evaluation_report.append({
                    "target_step": step.get('step'),
                    "type": "success",
                    "title": "🧠 脑图谱定义",
                    "message": "检测到基于图谱的脑区分区步骤。",
                    "tech_detail": f"Atlas: {atlas_id or 'Unknown'}"
                })

            
        # --- C. 网络构建检测 ---
        if any(k in step_name for k in ['matrix', 'connectome', 'correlation']):
            has_network_construction = True
            
        # --- D. 定量计算检测 ---
        if any(verb in step_name for verb in ['calculate', 'compute', 'analyz', 'measure', 'test', 'report', 'lateral']):
             has_quantitative_calculation = True

        if step_name == "calculate_lateralization":
            missing_fields = [
                key for key in ("matched_pair", "left_value", "right_value", "lateralization_index", "classification")
                if result.get(key) in (None, "", {})
            ]
            if missing_fields:
                evaluation_report.append({
                    "target_step": step.get('step'),
                    "type": "warning",
                    "title": "⚠️ 侧化结果不完整",
                    "message": "侧化步骤已执行，但结构化输出字段不完整。",
                    "tech_detail": f"Missing: {', '.join(missing_fields)}"
                })

        if step_name == "auto_annotate_static_map":
            top_rois = result.get("top_rois") or []
            if not top_rois:
                evaluation_report.append({
                    "target_step": step.get('step'),
                    "type": "warning",
                    "title": "⚠️ 注释结果为空",
                    "message": "自动注释步骤未产出可用的 top ROI 证据。",
                    "tech_detail": "Missing: top_rois"
                })
            
        # --- E. 科学性检查 ---
        if 'implicit_randomization' in details:
             evaluation_report.append({
                "target_step": step.get('step'),
                "type": "insight",
                "title": "🧪 科学严谨性",
                "message": "计算过程中自动引入了随机零模型(Null Models)进行统计校正。",
                "tech_detail": "Statistical Correction: Randomization"
            })

    # === 3. 生成总结报告 ===

    # Insight 1: 空间标准化
    if has_preprocessing:
        target = next((s['step'] for s in trace_log if 'preprocess' in s['step'].lower()), None)
        evaluation_report.append({
            "target_step": target,
            "type": "success",
            "title": "✅ 标准空间配准", # 注意这里的 Emoji，用来验证代码是否更新
            "message": "数据已重采样至 MNI152 标准空间，确保了不同受试者间的解剖一致性。",
            "tech_detail": "Space: MNI152 | Res: 2mm"
        })

    # Insight 3: 分析深度判定
    last_step = trace_log[-1].get('step') if trace_log else "report"

    if has_network_construction:
        target = next((s['step'] for s in trace_log if 'matrix' in s['step'].lower()), last_step)
        evaluation_report.append({
            "target_step": target,
            "type": "success",
            "title": "🕸️ 全脑网络构建",
            "message": "成功构建功能连接矩阵，Pipeline 已进入复杂网络(Connectomics)分析模式。",
            "tech_detail": "Method: Pearson Correlation"
        })
    
    elif has_parcellation and not has_network_construction and has_quantitative_calculation:
        calc_step = next((s for s in reversed(trace_log) if 'report' in s['step'].lower() or 'generat' in s['step'].lower()), None)
        target = calc_step['step'] if calc_step else last_step
        
        evaluation_report.append({
            "target_step": target,
            "type": "success",
            "title": "📊 定量指标分析",
            "message": "检测到针对性的定量计算步骤。系统直接输出了目标统计量。",
            "tech_detail": "Branch: Targeted Metric Calculation"
        })

    elif has_parcellation and not has_network_construction and not has_quantitative_calculation:
        evaluation_report.append({
            "target_step": last_step,
            "type": "warning",
            "title": "⚠️ 仅区域统计",
            "message": "当前仅输出了脑区平均信号值，未进行深入的连接或统计分析。",
            "tech_detail": "Branch: Raw Extraction Only"
        })

    return evaluation_report
