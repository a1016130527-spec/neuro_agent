# Gold / Manifest / Metric Audit

## 1. Manifest contract：决定 identity 与 provenance 的字段

高优先字段（跨脚本一致使用）：
- case identity: `case_id`（eval-unit 里是 `unit_id + parent_case_id`）
- family/split: `task_family`, `split`
- input: `input_path`, `resolved_input_path`, `local_source_path`, `sha256`
- gold: `gold_path`, `resolved_gold_path`, `gold_status`
- atlas: `atlas_path`, `atlas_labels_path`
- provenance: `source_group`, `carrier_group`, `source_url`, `source_file_id`, `locator_status`, `asset_status`

eval-unit 设计层在当前 `data500.csv` 中以聚合列保留：
- `design_unit_count`, `design_unit_ids`
- `design_source_case_kinds`, `design_counts_as_independent_source_case`
- `design_derived_from_unit_ids`, `design_variant_types`, `design_unit_families`

## 2. Gold 生成与引用边界

atlas-centric（roi/annotation/li）
- 由 `generate_consensus_gold.py` 基于 `reference_a + reference_b` 生成。
- roi_gold 含 dense-ish full ROI vector（`full_roi_vector` + `reference_evidence.consensus_full_roi_vector`）。

network_report
- `generate_network_report_gold.py` 仅提供 expected keys（section/metric/provenance）。

recovery
- `generate_recovery_gold.py` 从 manifest expected 字段构建 gold。

结论：五族都有 gold 闭环，但 gold“科学强度”不等价。

## 3. 历史 mismatch / 污染问题与当前状态

## 3.1 gold path mismatch
- `master_manifest_neurovault500.csv` 曾广泛 case->gold 错配（例如 `ROI_DEV_021 -> ROI_DEV_001.json`）。
- `benchmarks/reports/full_runs/audit_20260421/gold_path_repair_report.json` 显示已对 canonical 路径修补：
  - `before_wrong_atlas_gold_paths=260`
  - `after_wrong_atlas_gold_paths=0`
  - 同时清理了大量 net/rec 无效旧路径。
- `post_gold_repair_audit.json` 显示 active canonical manifest 中 atlas-centric 三族 gold 已填满且无 wrong。

## 3.2 仍存在的 manifest 层风险
- `data500.csv` 中 network_report/recovery 仍大量 `gold_blank`（各 99/100 仅 1 填充），需要 run-time generate gold。
- 多个旧 manifest（`legacy_base_case_manifest_220.csv`, `all_data_rerun_compatible_manifest.csv` 等）仍记录 historical wrong/missing gold path，不能直接当主评分输入。

## 3.3 exporter contamination 与 run 资产残留
- score contract 已修，但旧 run prediction/score 文件仍保留旧逻辑结果。
- 必须区分“代码已修”与“历史产物未重跑”。

## 4. Metric 体系审计

## 4.1 ROI（当前本质是 ROI quantification，不是 segmentation）
- primary metric：`mean(normalized(icc, pearson_r, spearman_rho, nmae, nrmse))`
- 含义：
  - `icc`：一致性
  - `pearson_r`：线性相关
  - `spearman_rho`：排序相关
  - `nmae/nrmse`：归一化误差（越低越好，经 `1-x` 归一）

`full_roi_rows / full_roi_vector / roi_rows` 作用：
- `roi_rows`：任务排名面（top-k 或 ranked subset）
- `full_roi_rows`：稳定全域 ROI 列表（按 stable domain sort）
- `full_roi_vector`：评分向量面（含 mean/mean_abs/max_abs/voxels 等）

paper-grade写法建议：
- 写“ROI quantification correlation-and-error benchmark”；
- 避免写成“分割精度 benchmark”。

## 4.2 Annotation
- gold：`accepted_label_aliases + consensus_roi_regions + accepted_annotation_records`
- metric：`accuracy + macro_f1 + ontology_aware_accuracy + recall_at_k` 取均值为 primary。
- 优点：可解释；风险：对 gold 别名/共识构造敏感。

## 4.3 Lateralization
评分依赖字段：
- `lateralization_index`
- `left_value/right_value`
- `classification`
- `matched_pair`

metric 角色：
- 分类面：`macro_f1`, `balanced_accuracy`
- 数值面：`li_mae`, `ccc`
- 配对面：`pair_success`

注意：数值 LI 与分类可出现“一个一致一个不一致”的分离，这不是 bug，而是 metric 设计与 gold 共识聚合方式导致。

## 4.4 Network_report / Recovery
- network_report 当前主分主要是结构覆盖与格式合规；无 graph 数值正确性 gold。
- recovery 当前主分主要是 expected 行为字段匹配 + provenance 覆盖；存在 manifest 同源风险。
- 结论：两者当前更像 formal contract benchmark，不是强科学能力 benchmark。

## 5. 文档与代码口径不一致（残余风险）

- `benchmarks/docs/contracts.md` 仍写“network_report/recovery out of scope”，且 ROI/annotation/li 的评分公式与当前 `score_case.py` 已不一致。
- 建议将该文档标注为 legacy，或更新到 v3/v4 契约，避免论文与审稿沟通时口径冲突。

## 6. 本文件结论

- manifest/gold 主体链路已可运行，但历史资产混杂、old path 残留、family 闭环强度不均。
- atlas-centric 三族可进入论文主评估；network/recovery 建议降级为 formal/附录证据。
