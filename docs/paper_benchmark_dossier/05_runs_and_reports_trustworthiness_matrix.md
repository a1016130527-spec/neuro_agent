# Runs & Reports Trustworthiness Matrix

## A. 可直接支撑论文主结果（条件：仅用于 atlas-centric）

| 资产 | 层级 | 结论 | 原因 |
|---|---|---|---|
| `reports/paper_main_benchmark_rerun_summary.csv` | main summary | `partial` | 可作为论文表输入，但需绑定其底层 run 与 score 版本审计，不可脱离 contract audit 单独引用 |
| `reports/v3_roi_quant_case_scores.csv`, `reports/v3_annotation_case_scores.csv`, `reports/v3_lateralization_case_scores.csv` | task-level scored | `partial` | 适合主文定量，但必须声明仅 atlas-main 三族 |
| `benchmarks/runs/export_contract_fix_30_20260422/*` | contract fix verification | `yes`(方法学证据) | 明确验证 ROI/LI 导出修复，不是最终大规模结果 |
| `benchmarks/runs/rerun30_roi_clean_raw_20260422/*` + `benchmarks/reports/full_runs/rerun30_roi_clean_raw_scores_20260422.csv` | clean rerun | `yes`(修复后 ROI 证据) | scorer source marker 全为 raw_result，能证明修复后真实评分路径 |

## B. 可作为附录/扩展/覆盖性说明

| 资产 | 层级 | 适用说明 | 为什么不宜主结果 |
|---|---|---|---|
| `benchmarks/manifests/data500.csv` | design/runtime manifest | 500 runtime cases + aggregated eval-unit design coverage | 这是数据/设计主表，不是评分结果 |
| `docs/current_benchmark_status_snapshot_v4.md` | claim/design bridge | 展示 220/280/500 与 use-case coverage | 非 score evidence |
| `benchmarks/runs/network_report_formal_slice_*` | formalization | network_report formal slice 进展 | metric 偏结构覆盖，能力结论弱 |
| `benchmarks/runs/recovery_formal_slice_expanded*` | formalization | recovery formal slice 进展 | 高分存在 manifest 同源风险 |
| `reports/paper_table_inputs_formal_family_summary.csv` | paper appendix input | formal family 规模与状态 | 不宜当主能力表 |
| `benchmarks/reports/local_asset_audit/*` | acquisition/readiness | 资产可用性和 gold 缺口 | 非模型性能 |

## C. 不能直接用于论文主结论（需隔离）

| 资产 | 风险类型 | 说明 |
|---|---|---|
| `benchmarks/runs/unified_eval_merged_atlas300_full_regold_20260421` 的 neuroagent ROI | payload contamination | ROI scorer-facing字段来自 `compute_roi_stats` 历史逻辑 |
| `benchmarks/runs/rerun30_task_process_compare_20260422` | old contaminated benchmark | guarded 重评分后 ROI neuroagent 全部 `contaminated_prediction_payload` |
| `benchmarks/reports/full_runs/unified_eval_merged_full_process_summary_20260421.csv` | mixed-quality unified report | 混有 ROI contamination 历史结果，且 net/rec 1.0 结构分不可当能力分 |
| `benchmarks/manifests/master_manifest_neurovault500.csv`（直接使用） | gold/path mismatch history | 历史错配显著；需先经过 canonical 修复流程 |

## 审计性补充

- `benchmarks/reports/full_runs/audit_20260421/findings.csv` 应视为“历史风险登记簿”。
- `benchmarks/reports/full_runs/rerun30_metric_process_comparison_guarded_20260422.md` 应视为“guard 生效证据”，不是最终性能报告。
