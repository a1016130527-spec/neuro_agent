# Snapshot V5 First-Pass Shortlist

这份 shortlist 只保留当前最稳的一批，不触发任何 manifest 改写。

## Selection Rule
- human_review_signal = present
- prior review recommendation is canonically positive
- required_followup is empty in the current ingestion-prep pack
- no direct overlap with current v4 canonical by source_url / sha256 / local_source_path

## Selected Cases (5)

| candidate_id | lane | source_manifest_origin | duplicate_risk | why_selected | required_followup |
| --- | --- | --- | --- | --- | --- |
| BULK_00183 | case_control / group_comparison | bulk_acquisition | medium | Successful-encoding contrast is explicitly controls greater than patients and remains a valid between-group task map rather than a within-task filename inference. | none |
| BULK_00184 | case_control / group_comparison | bulk_acquisition | medium | All-encoding-versus-rest task map is explicitly controls greater than patients and is a true case-control map from the Hashimoto cohort. | none |
| BULK_00207 | case_control / group_comparison | bulk_acquisition | medium | Explicit VBM control-versus-patient map with collection-level patient/control cohort description; strong group-comparison evidence and distinct structural modality. | none |
| BULK_00198 | lateralization | bulk_acquisition | medium | Explicit left-sided motor response map; simple but benchmark-relevant lateralization case with no direct v4 duplicate located. | none |
| BULK_00250 | lateralization | bulk_acquisition | medium | Explicit right-sided motor response map; complements NVW1_00024 and remains a viable lateralization base candidate. | none |

## Why Not Larger
- Annotation candidates remain outside the shortlist because annotation-gold preparation is still an explicit pre-canonical step.
- Meta-derived candidates remain outside the shortlist because provenance spot-checking is still open.
- Low-duplicate but unreviewed case-control / lateralization candidates are near-pass only; they should clear lane review first.

## Recommendation
- If you want a small canonical step, use only these 5 cases as the first-pass review target.
- Do not promote the rest of the 104 ingestion-ready candidates yet.
