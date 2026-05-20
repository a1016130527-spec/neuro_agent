# Snapshot V5 Update Action Checklist

最短路径目标：把当前状态从“只能很窄的小步”推进到“可执行的小步 canonical update”。

## Immediate
- 关闭 duplicate review：先处理 8 个 rejection family，再处理 5 个 ingestion-ready 但 `duplicate_risk=high` 的 family。
- 关闭 lane followup：annotation 先补 `annotation_gold_prep_before_canonicalization`，case_control / lateralization 先过 `lane_level_ingestion_review`。
- 关闭 meta-derived provenance：完成剩余 4 个 meta-derived 候选的 provenance spot-check。

## Before Any Small Update
- 只保留 `required_followup` 已清空、duplicate risk 已人工确认的极小子集。
- 复核该子集的 canonical insertion schema，确保沿用当前稳定字段：`candidate_id`, `source_url`, `local_source_path`, `sha256`, `use_case_family`, `analysis_type`, `aggregation_level`。
- 对拟进入 canonical 的子集再做一次与 v4 的重叠检查。

## Before Any Larger Update
- 不要在单一 NeuroVault 来源下做大步更新；先补跨来源候选，或明确接受 source concentration 风险。
- 降低 lane 失衡，避免只在 annotation / lateralization / case_control 三个 lane 上做大规模倾斜式扩张。
- 把 duplicate review 从 family representative 级别推进到 canonical-insertion ready 级别。
