# Paper Writing Mapping (Benchmark -> 论文章节)

## 1. Benchmark overview（主文）

建议写法：
- We design a multi-family benchmark with five task families (`roi_quant`, `annotation`, `lateralization`, `network_report`, `recovery`).
- We distinguish benchmark design inventory (220 base / 500 eval units) from scored main experiments.
- Main quantitative comparisons are reported on the atlas-centric scored slice (ROI quantification, annotation, lateralization).

建议附录补充：
- network_report/recovery 的 formalization 资产、可运行门控、扩展 acquisition 过程。

## 2. Task families 定义（避免误导）

- ROI: 写成“ROI quantification (vector consistency and error-based evaluation)”，不要写 segmentation benchmark。
- Annotation: 写成 label-level semantic recovery with ontology-aware matching。
- Lateralization: 明确 classification 与 numeric LI 是双通道指标。
- Network/report: 写成 structured report contract benchmark（当前不含强数值 graph-correctness gold）。
- Recovery: 写成 behavior-contract benchmark（当前基于 expected behavior/status/provenance）。

## 3. Data construction（方法章节）

建议结构：
1. Source discovery/hard-target/bulk acquisition（候选形成）
2. Resolve（locator）
3. Download & local staging（asset verify + sha256）
4. Manifest construction（master/unified/eval-unit）
5. Gold generation（consensus or formal templates）

关键必须写：
- `case` 与 `eval unit` 的区别。
- canonical manifest 与历史 manifest 的差异与修复（gold path repair）。

## 4. Evaluation protocol（评测章节）

建议写法：
- `manifest -> runner prediction payload -> score_case.py -> score.json -> aggregate/report`
- 明确 prediction payload 是统一评分契约文件，与 raw agent output 有边界。
- 同时声明：raw result 保留用于审计，scorer 仅读取 payload 的 scorer-facing 字段。

## 5. Reliability / audit note（建议单独小节 + appendix）

应诚实说明：
- 历史上存在 exporter contamination（ROI/LI）与 manifest gold/path mismatch。
- 当前修复：
  - export 改为 raw-result source
  - scorer 增加 contamination guard
  - canonical manifest 进行 gold path repair
- 旧 run 不与修复后 run 混用；附录给出 run 白名单/黑名单。

## 6. Main vs expanded results（结果章节拆分）

主结果（main table）：
- atlas-centric 三族（ROI/annotation/lateralization）

扩展结果（appendix/supplement）：
- network_report formal slice
- recovery formal slice
- acquisition/stress/final-closure coverage 审计

## 7. 引用优先级建议

主文优先：
1. `reports/paper_main_benchmark_rerun_summary.csv`
2. `reports/v3_*_summary.csv`（三族）
3. 修复证据 `rerun30_roi_clean_raw_scores_20260422.*`

附录优先：
1. `benchmarks/reports/full_runs/audit_20260421/*`
2. `benchmarks/reports/full_runs/rerun30_metric_process_comparison_guarded_20260422.*`
3. `reports/paper_table_inputs_formal_family_summary.csv`
