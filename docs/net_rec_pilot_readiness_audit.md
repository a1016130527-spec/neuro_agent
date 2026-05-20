# NET/REC Pilot Readiness Audit

这份审计只判断 `network_report` / `recovery` 是否具备进入下一轮 pilot 的条件，不采集数据，也不改 manifest。

## Summary

- `network_report`: `pilot-ready (bounded)`
- `recovery`: `pilot-ready (bounded)`
- 两个 family 都已经具备 baseline / neuroagent / gold generation / scorer / aggregate-export 的统一主路径。
- 它们没有出现在当前 `pilot_merged_v1`，所以缺的主要不是 runner 或 scorer，而是“下一轮 pilot 的 bounded manifest coverage”和一次正式 pilot 级重跑。

## network_report

- Baseline: `yes`
  证据：`benchmarks/scripts/run_network_report_baseline.py` 已接入 `benchmarks/scripts/run_batch.py`。
- NeuroAgent: `yes`
  证据：`benchmarks/scripts/run_network_report_neuroagent.py` 已接入 `run_batch.py`。
- Gold generation: `yes`
  证据：`benchmarks/scripts/generate_network_report_gold.py`，且 `run_batch.py --generate-gold` 已有分支。
- Scorer: `yes`
  证据：`benchmarks/scripts/score_case.py` 中 `TASK_POLICIES["network_report"]` 已定义 prediction / gold / scoring contract。
- Export: `yes (bounded)`
  证据：`benchmarks/scripts/summarize_run.py` 会为 `network_report` 生成 `paper_ready_network_report_table.csv`；`reports/unified_export_smoke_summary.csv` 标记 `paper_table_ready=yes`。
- 实际跑通证据：`benchmarks/runs/network_report_hardened_smoke_mainrun/case_index.csv` 显示 6/6 case 的 baseline、neuroagent、gold、score 全部成功，`aggregate_metrics.json` 无失败。
- 当前判定：`pilot-ready (bounded)`，不是只剩 MVP，也不是 baseline-only。

当前仍差的不是核心功能，而是：

- 当前 `reports/pilot_execution_summary.json` / `reports/pilot_family_level_results.csv` 没有 `network_report`，说明它还没有被正式纳入当前 pilot。
- 当前仓库里最强的已验证 family 覆盖仍是 6-case hardened smoke slice；更大的 `network40.case_ids.txt` 和 `network_report_eval_unit_mapping.csv` 存在，但还没被拉进正式 pilot 结果。
- 已有 unified export 主要体现在 `network_report_smoke_mainrun`，而 `network_report_hardened_smoke_mainrun` 目录中没有现成 `paper_exports/` 落盘产物，说明 neuroagent-inclusive export 需要按现有脚本再跑一次 `summarize_run.py` 才会形成完整留痕。

最短接入下一轮 pilot 的动作：

1. 从现有 `network_report` 家族中挑一个 bounded pilot slice。
2. 把这批 case 放进下一轮 pilot manifest。
3. 用现有 `run_batch.py` 跑 `human_typical_baseline + neuroagent + --generate-gold + --score`。
4. 跑 `benchmarks/scripts/summarize_run.py` 生成 `summary_report.json` 和 `paper_exports/`。

## recovery

- Baseline: `yes`
  证据：`benchmarks/scripts/run_recovery_baseline.py` 已接入 `run_batch.py`。
- NeuroAgent: `yes`
  证据：`benchmarks/scripts/run_recovery_neuroagent.py` 已接入 `run_batch.py`。
- Gold generation: `yes`
  证据：`benchmarks/scripts/generate_recovery_gold.py`，且 `run_batch.py --generate-gold` 已有分支。
- Scorer: `yes`
  证据：`benchmarks/scripts/score_case.py` 中 `TASK_POLICIES["recovery"]` 已定义 recovery contract。
- Export: `yes (bounded, partial contract)`
  证据：`benchmarks/scripts/summarize_run.py` 会生成 `paper_ready_recovery_table.csv`；`reports/unified_export_smoke_summary.csv` 说明 unified export 已存在，但 `paper_table_ready=partial`。
- 实际跑通证据：`benchmarks/runs/recovery_hardened_smoke_mainrun/case_index.csv` 显示 4/4 case 的 baseline、neuroagent、gold、score 全部成功，`aggregate_metrics.json` 无失败。
- 当前判定：`pilot-ready (bounded)`，不是 MVP-only，也不是 baseline-only。

当前仍差的主要是：

- 当前 `reports/pilot_execution_summary.json` / `reports/pilot_family_level_results.csv` 没有 `recovery`，说明它还没有被正式纳入当前 pilot。
- 当前仓库里最强的已验证 family 覆盖仍是 4-case hardened smoke slice；更大的 `recovery30.case_ids.txt` 存在，但还没形成正式 pilot 级结果。
- `recovery` 的 unified export 虽然已经存在，但文档里仍把它标成 `paper_table_ready=partial`，原因是 manuscript-facing recovery 表格语义还不够稳定。

最短接入下一轮 pilot 的动作：

1. 从现有 `recovery` 家族中挑一个 bounded pilot slice。
2. 把这批 case 放进下一轮 pilot manifest。
3. 用现有 `run_batch.py` 跑 `human_typical_baseline + neuroagent + --generate-gold + --score`。
4. 跑 `benchmarks/scripts/summarize_run.py` 生成 `summary_report.json` 和 `paper_exports/`。

## Final Judgment

- `network_report`: 已支持 baseline / neuroagent / scorer / export，状态是 `pilot-ready (bounded)`。
- `recovery`: 已支持 baseline / neuroagent / scorer / export，状态也是 `pilot-ready (bounded)`。
- 如果你的“下一轮 pilot”接受 bounded family slice，这两个 family 都可以纳入。
- 如果你要求的是“已经像 annotation / lateralization 一样在正式 pilot 里有家族级结果沉淀”，那它们还差一步：把现有 hardened smoke 主路径提升为正式 pilot manifest 覆盖并产出对应 pilot summary。
