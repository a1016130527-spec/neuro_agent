# Open Issues and Next Actions

## P0（必须完成，才能锁定论文主版）

1. 重新定义并冻结“主结果 run 白名单”
- 明确只接受修复后 payload contract 的 run。
- 产出不可混用清单（旧污染 run 黑名单）。

2. 对 atlas-main 做一次完整“修复后全量重跑”
- 目标：不仅 30-case/6-case，而是完整主表规模。
- 要求：所有 neuroagent ROI payload marker 必须是 `raw_result*`，并通过 guard。

3. 主文统一口径
- 主结果只写 atlas-centric 三族。
- network/recovery 移到 formal/appendix，不写为核心能力胜负结论。

## P1（强烈建议）

1. 更新 `benchmarks/docs/contracts.md`
- 当前文档与代码口径严重漂移（score status、metric 定义、family scope）。

2. 为 network_report 增加数值正确性 gold
- 现在只校验 key presence，不足以支撑科学能力结论。

3. 为 recovery 去同源化
- 避免 prediction 与 gold 同时直接取 manifest expected 字段。
- 增加真实恢复执行证据字段（失败类型、修复动作、重试轨迹）。

## P2（收敛与可审稿性增强）

1. 产出一个“paper_release_manifest + paper_release_run_bundle”
- 固定 case 列表、固定 scorer 版本、固定报告。

2. 增加 run-level provenance checksum
- 对 prediction/gold/score 三元组做哈希登记，避免后续误混旧文件。

3. 增加自动一致性 CI
- 校验 case_id 与 gold 对齐
- 校验 ROI marker 不可回退到 compute_roi_stats
- 校验 net/rec 不出现“全 1.0 但无数值 gold”的误用告警

## 仍未解决的关键矛盾

- 论文汇总表引用的部分 run 目录（如 `all_data_rerun_atlas_20260415`）其 `aggregate_metrics.json/case_index.csv` 与实际 `scores/` 状态不一致，说明存在后补评分或跨脚本产物叠加。
- 这不一定是结果错误，但会影响审稿可复核性；建议在 paper release 前统一单一可追溯 run。
