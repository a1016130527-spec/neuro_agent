# NeuroAgent Benchmark System Overview (Paper Dossier)

## 1. 结论先行

基于当前仓库实证，NeuroAgent 的 benchmark 体系应严格拆成四层：

1. 方法宣称层（paper claim）
- 面向广义静态脑图分析，不仅 atlas ROI，还覆盖 annotation / lateralization / network_report / recovery，且文档中继续外推到 task-fMRI stat map、lesion-oriented、group-comparison、meta-derived、roi_table、morphometry 等 use-case。

2. benchmark 设计层（manifest / inventory）
- canonical 设计是 `220` base cases + `280` derived eval units = `500` eval units。
- 证据：`benchmarks/manifests/data500.csv`（500 runtime case；通过 `design_unit_count/design_unit_ids/design_variant_types` 聚合记录 220 base + 280 derived eval-unit 设计）。

3. 实际主结果层（scored main results）
- 当前真正稳定可复核的“主评分闭环”仍主要是 atlas-centric 三族：`roi_quant / annotation / lateralization`。
- 历史上网络与恢复虽然常被跑进统一表，但评分契约更偏“结构覆盖/模板一致”，不能直接等价于科学能力主结果。

4. 扩展/formalization/acquisition 层
- 大量脚本与产物用于扩充 feeder、formal slice、source refresh、targeted reacquisition、3x stress/acquisition、hard-target 收敛。
- 这些资产对“coverage 与可运行池”有价值，但不能自动当成主实验成绩。

## 2. Family 维度总图

## 2.1 roi_quant
- 任务语义：对输入脑图进行 ROI 量化并输出 ROI 排名 + 全域向量。
- 输入：manifest 的 `resolved_input_path/input_path` + `atlas_path` + `atlas_labels_path`。
- gold 结构：`generate_consensus_gold.py` 生成 dual-reference consensus，核心字段 `accepted_roi_vector/full_roi_vector/reference_evidence`。
- runner 输出（scorer-facing）：`task_result.roi_rows/full_roi_rows/full_roi_vector`。
- scorer 实读：`score_case.py` 优先 `_prediction_full_roi_rows`，用于向量对齐后算 `icc/pearson_r/spearman_rho/nmae/nrmse`。
- 主指标：`primary_score = mean(normalized(icc, pearson, spearman, nmae, nrmse))`。
- 当前运行状态：
  - 历史统一大跑存在 exporter contamination（旧 run）。
  - 新修复 run（如 `rerun30_roi_clean_raw_20260422`）已把 scorer source 切到 `raw_result.roi_table`，可用于“修复后行为”证据。
- 论文主结果适配：可用，但必须明确“修复前后 run 不可混用”。

## 2.2 annotation
- 任务语义：给出 top 注释标签与别名。
- 输入：同 atlas-centric。
- gold：consensus gold 的 `accepted_label_aliases/consensus_roi_regions/accepted_hemisphere_parse`。
- runner 输出：`annotations/normalized_label/top_label_aliases`（伴随 `roi_rows`）。
- scorer 实读：`score_annotation` 用 `pred top1/topk` 对比 gold labels，算 `accuracy/macro_f1/ontology_aware_accuracy/recall_at_k`。
- 当前状态：闭环完整；但表现波动较大，且受 gold 共识口径影响。
- 论文主结果适配：可作为主结果 family（但描述需保守，不宜夸大）。

## 2.3 lateralization
- 任务语义：双侧配对 + LI + 分类。
- 输入：同 atlas-centric + query 解析。
- gold：`accepted_bilateral_pairs/accepted_classifications/li_tolerance/reference_a_li/reference_b_li`。
- runner 输出：`matched_pair/left_value/right_value/lateralization_index/classification`。
- scorer 实读：
  - 分类：`macro_f1/balanced_accuracy`
  - 数值：`li_mae`（对 gold LI 均值）+ `ccc`
  - 配对：`pair_success`
- 当前状态：闭环存在，但历史有“导出重算覆盖 raw”风险；修复版已改为 raw lateralization_json 出口。
- 论文主结果适配：可用，但需解释“LI 数值与分类可出现分离”的指标性质。

## 2.4 network_report
- 任务语义：网络报告结构化输出。
- 输入：network-like artifact（json/csv/cifti/nifti 等）。
- gold：`generate_network_report_gold.py` 仅给 expected section/metric keys/provenance fields。
- runner 输出：`report_sections/graph_metrics/provenance`。
- scorer 实读：字段覆盖率与格式完整性，不比较 graph metric 数值正确性。
- 当前状态：formalization 与大规模跑通都有，但得分常 1.0，反映的是“契约满足”而非网络科学能力。
- 论文主结果适配：不建议放主表做能力结论；更适合附录中的“formal contract coverage”。

## 2.5 recovery
- 任务语义：异常/边界条件下的 warning/repair 行为。
- 输入：manifest case + recovery artifact。
- gold：`generate_recovery_gold.py` 从 manifest 的 `expected_behavior/expected_warning` 生成。
- runner 输出：`status/warning_expected/behavior/provenance`。
- scorer 实读：行为、warning、status 与 provenance 覆盖。
- 当前状态：闭环稳定，但容易模板同源（prediction 与 gold 都来自 manifest 预期字段）。
- 论文主结果适配：不宜作为主能力证明，适合附录 formal/reliability。

## 3. 层级映射（必须分开）

| 层 | 仓库内典型资产 | 当前可用于论文的定位 |
|---|---|---|
| paper claim layer | `docs/current_benchmark_status_snapshot_v4.md`、taxonomy/use-case 文档群 | 写方法边界与目标覆盖 |
| benchmark design/runtime layer | `legacy_base_case_manifest_220.csv`、`data500.csv` | `data500.csv` 是当前 500 数据主表；设计 unit 信息以 `design_*` 聚合列保留 |
| actual scored layer | `benchmarks/runs/*/scores` + `score_case.py` | 只有满足契约且无污染的 run 才能进主结论 |
| expansion/formalization/acquisition | formal slice / hard target / bulk / 3x 脚本与报告 | 主要用于附录、覆盖性与工程演进证据 |

## 4. 数据流总览（source -> score -> report）

1. Source discovery / candidate harvesting
- 典型脚本：`harvest_*`, `build_master_manifest_neurovault500.py`。

2. Resolve（定位来源，不下载）
- `resolve_public_assets.py`：补 locator 字段、`locator_status/confidence/resolved_by`。

3. Download / local staging（下载并回写）
- `download_resolved_assets.py`：写 `local_source_path/resolved_input_path/sha256/asset_status`。

4. Manifest 组织
- master / unified / eval-unit / formal-slice manifests。

5. Runner
- atlas-centric：`run_human_typical_baseline.py` / `run_neuroagent.py` / `run_reference_a.py` / `run_reference_b.py`。
- net/rec：`run_network_report_*` / `run_recovery_*`。

6. Gold
- atlas-centric：`generate_consensus_gold.py`。
- network/recovery：`generate_network_report_gold.py` / `generate_recovery_gold.py`。

7. Scorer
- `score_case.py` 读取 prediction JSON（即 scorer payload）与 gold JSON，输出 `*.score.json`。

8. Aggregation / report
- `run_batch.py` 聚合 `aggregate_metrics.json`。
- `summarize_run.py`、`build_v2/v3_*reports.py`、`benchmarks/reports/full_runs/*` 输出汇总与审计。

## 5. 当前 paper evidence 边界（系统级）

- 可信主结果边界：优先 atlas-centric（roi_quant/annotation/lateralization）且需限定在“已修复 payload contract 后”的 run。
- 扩展证据边界：network_report/recovery 更适合写成 formal benchmark 能力与覆盖性，不宜直接写成科学任务能力 SOTA 结论。
- 风险边界：旧 run 的污染与旧文档口径不一致（见后续审计文件）必须显式隔离。
