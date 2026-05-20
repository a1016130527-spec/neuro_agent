# Benchmark File Map (责任边界)

## 1. Manifest 资产与职责

| 路径 | 主要职责 | 不负责 |
|---|---|---|
| `benchmarks/manifests/legacy_base_case_manifest_220.csv` | 220 base case legacy 母表（5 family 不均衡） | 不保证已下载、已评分、可直接论文主表 |
| `benchmarks/manifests/master_manifest_neurovault500.csv` | NV500 设计母表（5x100） | gold/path 一致性历史上有错配风险 |
| `benchmarks/manifests/data500.csv` | 当前 500 数据主表：500 个唯一 runtime `case_id`，并用 `design_*` 列保留 500 eval-unit 设计信息 | 不保证 network/recovery gold 全齐（存在大量 blank）；不是全部已评分主结果 |
| `benchmarks/manifests/network_report_formal_slice_manifest*.csv` | network_report formal slice 运行清单 | 不代表主结果层 |
| `benchmarks/manifests/recovery_formal_slice_manifest.csv` | recovery formal slice 清单 | 不等于主实验主表 |
| `benchmarks/manifests/all_data_rerun_compatible_manifest.csv` | all-data rerun 的兼容清单（393） | 不等于 canonical 500 设计口径 |

## 2. Resolve / Download / Gold / Score 核心脚本

| 脚本 | 负责什么 | 不负责什么 |
|---|---|---|
| `benchmarks/scripts/resolve_public_assets.py` | source locator 解析与字段回写（`locator_*`, `resolved_by`） | 不下载文件，不评分 |
| `benchmarks/scripts/download_resolved_assets.py` | 下载/拷贝资源并回写 `resolved_input_path/sha256/asset_status` | 不生成 gold，不评分 |
| `benchmarks/scripts/generate_consensus_gold.py` | atlas-centric 双参考 gold 生成 | 不运行方法，不评分 |
| `benchmarks/scripts/generate_network_report_gold.py` | network_report MVP gold（结构字段） | 不提供数值 graph gold |
| `benchmarks/scripts/generate_recovery_gold.py` | recovery gold（expected behavior/warning/status） | 不验证真实恢复执行质量 |
| `benchmarks/scripts/score_case.py` | prediction vs gold 统一评分输出 | 不负责生成 prediction/gold |

## 3. Runner 脚本职责

| 脚本 | 负责什么 | 不负责什么 |
|---|---|---|
| `run_neuroagent.py` | neuroagent raw 执行 + scorer payload 导出（atlas-centric） | 不直接算最终分数 |
| `run_human_typical_baseline.py` | baseline atlas-centric payload | 不生成 gold |
| `run_reference_a.py`, `run_reference_b.py` | 参考输出，供共识 gold 生成 | 不是主模型评分结果 |
| `run_network_report_baseline.py`, `run_network_report_neuroagent.py` | network_report prediction payload | 不提供数值正确性 gold |
| `run_recovery_baseline.py`, `run_recovery_neuroagent.py` | recovery prediction payload | 不证明真实恢复能力充分性 |
| `run_batch.py` | 编排 manifest->runner->gold->score->aggregate 全链路 | 不自动判断论文可信度 |

## 4. Orchestrator / formalization / acquisition 脚本（重点）

| 脚本 | 主要用途 | 产物应如何解读 |
|---|---|---|
| `run_formalization_and_lateralization_quick_close.py` | network/recovery formal + lateralization quick close 编排 | 主要是 gap closure 与 formal gate，不是主结果分数 |
| `run_network_report_formal_expansion.py` | 扩 network feeder/slice 与准备状态 | 覆盖扩展与可运行性证据 |
| `run_recovery_formal_expansion.py` | recovery formal feeder/slice 扩展 | formalization 进展证据 |
| `run_bulk_acquisition_and_validation.py` | 批量候选下载与验证 | acquisition gain 与可用资产增长 |
| `run_one_shot_final_data_closure.py` | final closure 总编排 | 是收敛执行流水，不直接等于主实验结果 |

## 5. 关键报告与职责边界

| 路径 | 作用 | 不能当什么 |
|---|---|---|
| `benchmarks/reports/full_runs/unified_eval_merged_full_process_summary_20260421.csv` | 500x2 的全量过程分数汇总 | 不自动保证无污染/无同源泄漏 |
| `benchmarks/reports/full_runs/audit_20260421/*` | 历史问题审计（污染、错配、泄漏） | 不是新的模型性能结果 |
| `benchmarks/reports/full_runs/rerun30_metric_process_comparison_guarded_20260422.*` | guard 生效验证（旧 payload 被拒） | 不是完整主 benchmark 重跑 |
| `benchmarks/reports/full_runs/rerun30_roi_clean_raw_scores_20260422.*` | 修复后 ROI raw-source 小规模证据 | 样本仅 6 ROI case，不能替代全主跑 |
| `reports/paper_main_benchmark_rerun_summary.csv` | 论文表输入级摘要 | 需结合 run-level contract 状态审计后使用 |

## 6. 文件间关系（简图）

`master/eval/unified manifests`
-> `run_batch.py` 选择 case
-> `run_*` 生成 prediction
-> `generate_*_gold.py` 生成或物化 gold
-> `score_case.py` 输出 score
-> `aggregate_metrics.json` / 汇总脚本产出报告

关键提醒：
- 覆盖审计、formalization、acquisition 报告与“主 benchmark score”是不同层，不可混写。
