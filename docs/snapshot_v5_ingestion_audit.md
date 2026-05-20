# Snapshot V5 Ingestion Audit

这份审计只处理 snapshot v5 ingestion-prep，不修改任何 canonical manifest，也不做 canonical update。

## Headline
- Ingestion-ready candidates audited: 104
- First-pass canonical-delta shortlist: 5
- Near-pass after lane review: 3
- Direct overlap with current v4 canonical by `source_url` / `sha256` / `local_source_path`: 0

## Distribution By Lane
- annotation: 38
- case_control / group_comparison: 29
- lateralization: 33
- meta_derived: 4

## Distribution By Source
- source_group `neurovault`: 104
- source_db `neurovault`: 104

Supplementary source-manifest-origin split:
- blocker_recovery: 34
- bulk_acquisition: 32
- gap_closing: 38

## Distribution By Provenance / Duplicate / Pilot
- provenance_strength `strong`: 104
- duplicate_risk `high`: 5
- duplicate_risk `low`: 20
- duplicate_risk `medium`: 79
- pilot_status `stable_success`: 104

## Most Stable First-Pass Canonical Delta
定义：已有正向人工复核信号、在当前 ingestion-prep 输出里没有剩余 `required_followup`、且未发现与 v4 canonical 的直接重叠。

| candidate_id | lane | duplicate_risk | why_selected | required_followup |
| --- | --- | --- | --- | --- |
| BULK_00183 | case_control / group_comparison | medium | Successful-encoding contrast is explicitly controls greater than patients and remains a valid between-group task map rather than a within-task filename inference. | none |
| BULK_00184 | case_control / group_comparison | medium | All-encoding-versus-rest task map is explicitly controls greater than patients and is a true case-control map from the Hashimoto cohort. | none |
| BULK_00207 | case_control / group_comparison | medium | Explicit VBM control-versus-patient map with collection-level patient/control cohort description; strong group-comparison evidence and distinct structural modality. | none |
| BULK_00198 | lateralization | medium | Explicit left-sided motor response map; simple but benchmark-relevant lateralization case with no direct v4 duplicate located. | none |
| BULK_00250 | lateralization | medium | Explicit right-sided motor response map; complements NVW1_00024 and remains a viable lateralization base candidate. | none |

Shortlist by lane:
- case_control / group_comparison: 3
- lateralization: 2

## Sidecar-Preferred Holds
这些候选仍是 ingestion-ready，但在保守策略下更适合继续留在 sidecar 层。
- sidecar_hold_annotation_gold_prep: 36
- sidecar_hold_high_duplicate_pressure: 2
- sidecar_hold_lane_review_before_canonical: 55
- sidecar_hold_meta_provenance_spot_check: 4
- sidecar_hold_reviewed_sidecar_only: 2

Reasoning highlights:
- `sidecar_hold_annotation_gold_prep`: annotation lane 仍需 gold prep；这会把 canonical 化从“可小步推进”变成“需要额外标注准备”。
- `sidecar_hold_meta_provenance_spot_check`: meta-derived lane 数量少但语义敏感，适合在 provenance spot-check 后再进 canonical。
- `sidecar_hold_high_duplicate_pressure`: ingestion-ready 不等于适合首轮 canonical；高重复压力候选先留 sidecar 更稳。
- `sidecar_hold_reviewed_sidecar_only`: 已有人工复核明确建议保留 sidecar，不应挪进 first-pass canonical delta。
- `sidecar_hold_lane_review_before_canonical`: 语义上可用，但缺少正向人工 canonical 复核，不宜放进首轮最稳批次。

Near-pass notes:
- `BLKLIVE_00011`, `BLK_00220`, `BLK_00245` 是下一梯队：都已 `unique_after_union_dedup` 且 `duplicate_risk=low`，但仍缺 lane-level ingestion review，因此这轮没有放进 first-pass shortlist。

## Audit Judgment
- Full 104-case canonical update: not recommended.
- Small-step canonical update against the 5-case shortlist: yes, this is now defensible.
- Recommended operating mode: keep the 99 non-shortlisted candidates in sidecar until their lane-specific followup is closed.
