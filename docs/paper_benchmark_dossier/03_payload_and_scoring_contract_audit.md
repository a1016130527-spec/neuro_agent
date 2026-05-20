# Payload & Scoring Contract Audit

## 1. score_case.py 输入契约（prediction JSON）

`score_case.py` 统一要求顶层至少含：
- `case_id`, `task_family`, `method`, `task_result`

family 关键 prediction 字段（`TASK_POLICIES`）：
- roi_quant: `roi_rows`, `full_roi_rows`(或`full_roi_vector`), `requested_atlas/resolved_atlas`, `roi_agent_metadata`
- annotation: `annotations`, `normalized_label`, `top_label_aliases`
- lateralization: `matched_pair`, `left_value`, `right_value`, `classification`
- network_report: `report_sections`, `graph_metrics`, `provenance`
- recovery: `status`, `warning_expected`, `behavior`, `provenance`

## 2. raw result vs scorer payload 边界

- raw result：`run_neuroagent.py` 写入 `neuroagent_raw/<case>.result.json`。
  - 包含 `roi_table`, `annotation_json`, `lateralization_json` 等。
- scorer payload：`run_neuroagent.py` 再导出到 `neuroagent/<case>.json` 的 prediction。
  - 这个文件才被 `score_case.py` 消费。

因此：score 的对象是 scorer payload，不是 raw result 本体。

## 3. ROI/LI contamination 历史与修复核查

## 3.1 历史问题（已被审计文件确认）
- 旧 neuroagent ROI payload 存在 `compute_roi_stats` 覆盖 scorer-facing ROI 字段。
- 旧 lateralization payload 存在 wrapper 重算覆盖 raw lateralization 的问题。
- 证据：`benchmarks/reports/full_runs/audit_20260421/findings.csv`，`anomaly_score_audit_20260422.md`。

## 3.2 当前代码状态（已修）
- `run_neuroagent.py`：
  - ROI scorer source 改为 `raw_result.roi_table` 导出的 `roi_rows/full_roi_rows/full_roi_vector`。
  - `compute_roi_stats(...)` 仅写 `qa.recomputed_roi_stats` + `qa.roi_consistency_check`，不参与评分字段。
  - LI scorer source 改为 `raw_result.lateralization_json`；重算结果仅入 `qa.recomputed_lateralization`。
- `score_case.py`：新增 neuroagent ROI source guard：
  - 若 source marker 含 `compute_roi_stats`，返回 `score_status=contaminated_prediction_payload`。
  - 同时要求 raw marker 必须是：`raw_result`, `raw_result.roi_table`, `raw_result_roi_table` 等固定值。

## 4. 字段级评分与 QA 边界

## 4.1 ROI
参与评分：
- `task_result.roi_rows`（排名面）
- `task_result.full_roi_rows/full_roi_vector`（全域向量面）

不参与评分（审计用）：
- `qa.recomputed_roi_stats`
- `qa.roi_consistency_check`

## 4.2 Lateralization
参与评分：
- `task_result.matched_pair`
- `task_result.left_value/right_value/lateralization_index/classification`

不参与评分（审计用）：
- `qa.recomputed_lateralization`
- `qa.lateralization_consistency_check`

## 4.3 Network / Recovery
参与评分：
- network_report: `report_sections/graph_metrics/provenance`
- recovery: `status/warning_expected/behavior/provenance`

QA 目前主要通过报告脚本与 trace，不是主要 penalty 来源。

## 5. baseline/reference/neuroagent contract 一致性审计

- baseline 与 neuroagent（atlas-centric）在 scorer-facing核心字段上基本对齐（roi/annotation/li）。
- reference A/B 结构与 scorer payload 不完全同构（它们服务于 gold 生成，不直接作为主 comparison score 输入）。
- net/rec baseline method 名称是 `fixed_*`，但 payload 字段满足 score_case 对应 family 契约。

## 6. 真实 case 证据

## Case A: ROI_DEV_001（旧污染）
- 旧 prediction: `benchmarks/runs/unified_eval_merged_atlas300_full_regold_20260421/neuroagent/ROI_DEV_001.json`
- 旧 raw: `.../neuroagent_raw/ROI_DEV_001.result.json`
- 现象：prediction 中 marker 为 `compute_roi_stats*`，与 raw ROI table 不一致。

## Case B: ROI_DEV_001（新修复）
- 新 prediction: `benchmarks/runs/rerun30_roi_clean_raw_20260422/neuroagent/ROI_DEV_001.json`
- marker: `roi_backend=raw_result`, `ranked_rows_source=raw_result.roi_table`, `scoring_source=raw_result_roi_table`
- 对应 score：`.../scores/ROI_DEV_001.neuroagent.score.json` 正常 `ok`。

## Case C: LI_DEV_004（修复后 raw vs recompute 显式分离）
- prediction: `benchmarks/runs/export_contract_fix_30_20260422/neuroagent/LI_DEV_004.json`
- scorer字段来自 raw：`lateralization_index=0.1329`, `classification=bilateral`
- QA重算单独记录：`recomputed_lateralization.lateralization_index=0.2473`, `classification=left_lateralized`
- 说明：重算不再覆盖评分字段。

## 7. 哪些 run 仍受旧污染

明确受旧 ROI contamination 影响的典型 run：
- `unified_eval_merged_atlas300_full_regold_20260421`（旧 payload marker 仍指向 compute_roi_stats）
- `rerun30_task_process_compare_20260422`（guard 重评分后 ROI neuroagent 全部被标记 contaminated）

修复后可用于“新契约证据”的 run：
- `export_contract_fix_30_20260422`（ROI+LI contract 修复验证）
- `rerun30_roi_clean_raw_20260422`（ROI raw-source clean rerun）

## 8. 审计结论

- 代码层面，ROI/LI contamination 隔离机制已实现（export 侧 + score guard 双保险）。
- 资产层面，旧 run 仍大量存在，论文使用时必须按 run 切层，不能跨 run 混算。
