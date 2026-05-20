# NeuroAgent Benchmark 执行摘要（给负责人）

## 现在 benchmark 到底是什么

- 仓库里实际上存在两套“同时在说话”的体系：
1. 设计库存体系：220 base / 500 eval units，五个 family 各 100。
2. 实际评分体系：真正能稳妥当主结果的仍是 atlas-centric 三族（roi_quant/annotation/lateralization）。

- network_report 与 recovery 现在更像“formal contract benchmark”：
  - 能跑、能打分，但分数主要反映结构字段满足，不足以直接证明科学任务能力。

## 论文主实验现在应依赖哪些资产

优先依赖：
- atlas-centric 三族的修复后评分资产（尤其要包含新的 payload contract 修复证据）。
- `reports/paper_main_benchmark_rerun_summary.csv` 可作为主表输入，但必须同时附 run 白名单与 contract 审计说明。
- `benchmarks/runs/export_contract_fix_30_20260422` 与 `benchmarks/runs/rerun30_roi_clean_raw_20260422` 作为修复完成证据。

## 哪些旧结果不能再混用

- 含旧 ROI exporter contamination 的 run（典型：`unified_eval_merged_atlas300_full_regold_20260421` 的 neuroagent ROI payload）。
- `rerun30_task_process_compare_20260422` 原始结果不能当修复后真实表现；guard 重评分已经证明其 ROI payload 被污染。
- 任何直接基于旧 `master_manifest_neurovault500.csv` 错配 gold_path 的评分都不能作为最终论文证据。

## 当前可信边界

- 可主文：atlas-centric 三族（前提：修复后 run，且不与旧 run 混合）。
- 可附录：network/recovery formalization、acquisition/stress/coverage 审计。
- 不可主文：仅体现 inventory/coverage 的表，或存在历史污染的旧分数。

## 下一步最重要的收敛动作（按优先级）

1. 冻结主结果 run 白名单，禁止旧污染 run 混入。
2. 对 atlas-main 做一次修复后全量重跑并出唯一 paper release bundle。
3. 更新 contracts 文档到现行代码口径，补充 network/recovery 的限制性声明。
4. 主文与附录分层写法锁死：主文只给三族主结果，formal family 放附录并标注“contract-level evidence”。
