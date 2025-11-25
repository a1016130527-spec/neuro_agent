# app/agents/evaluator.py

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
        
        # --- A. 预处理检测 ---
        if any(k in step_name for k in ['preprocess', 'standardize', 'resample']):
            has_preprocessing = True
            
        # --- B. 提取/分区检测 (🔥 核心修改区) ---
        if any(k in step_name for k in ['parcell', 'extract', 'masker']): 
            has_parcellation = True
            
            # 🎯 策略：无论是 AAL 还是 Schaefer，都生成 Success (黄色/高亮) 卡片
            
            if 'aal' in details.lower(): 
                evaluation_report.append({
                    "target_step": step.get('step'),
                    "type": "success",  # 🔥 改为 success 以获得黄色/高亮样式
                    "title": "🧠 脑图谱定义 (AAL)",
                    "message": "检测到解剖学分析需求，已使用 AAL (Anatomical Automatic Labeling) 图谱进行脑区划分。",
                    "tech_detail": "Type: Anatomical | ROI: 116"
                })
                
            elif 'schaefer' in details.lower(): 
                # 🔥 Schaefer 高亮卡片
                evaluation_report.append({
                    "target_step": step.get('step'),
                    "type": "success",  # 🔥 改为 success 以获得黄色/高亮样式
                    "title": "🧠 脑图谱定义 (Schaefer)",
                    "message": "检测到功能网络分析需求，已使用 Schaefer 2018 多尺度功能图谱。该图谱基于静息态功能连接梯度划分。",
                    "tech_detail": "Type: Functional | ROI: 100-1000"
                })
            
        # --- C. 网络构建检测 ---
        if any(k in step_name for k in ['matrix', 'connectome', 'correlation']):
            has_network_construction = True
            
        # --- D. 定量计算检测 ---
        if any(verb in step_name for verb in ['calculate', 'compute', 'analyz', 'measure', 'test', 'report', 'lateral']):
             has_quantitative_calculation = True
            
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