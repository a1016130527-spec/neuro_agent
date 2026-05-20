# Snapshot V5 Rejection Root-Cause Audit

这份审计只分析 snapshot v5 ingestion-prep 的 rejection，不修改任何 manifest，也不做 canonical update。

## Headline
- Rejection total: 8
- Pilot closed-loop status remains stable overall: baseline=True, neuroagent=True, scorer=True, export=True
- These rejections are therefore not caused by runtime failure; they are ingestion-governance holds.

## The 8 Rejections
| candidate_id | lane | primary_root_cause | rejection_reason | dedup_group_size | salvageability | permanent_exclude |
| --- | --- | --- | --- | --- | --- | --- |
| BLK_00011 | case_control / group_comparison | duplicate pressure | high_duplicate_pressure | 25 | possible_after_manual_review | no |
| BULK_00082 | case_control / group_comparison | duplicate pressure | high_duplicate_pressure | 10 | possible_after_manual_review | no |
| BULK_00192 | case_control / group_comparison | insufficient independence | independence_not_stable; high_duplicate_pressure | 6 | unlikely | yes |
| BLK_00003 | case_control / group_comparison | duplicate pressure | high_duplicate_pressure | 23 | possible_after_manual_review | no |
| BLK_00001 | case_control / group_comparison | duplicate pressure | high_duplicate_pressure | 16 | possible_after_manual_review | no |
| BLK_00010 | case_control / group_comparison | duplicate pressure | high_duplicate_pressure | 8 | possible_after_manual_review | no |
| BULK_00208 | case_control / group_comparison | duplicate pressure | high_duplicate_pressure | 9 | possible_after_manual_review | no |
| BULK_00301 | meta_derived | duplicate pressure | high_duplicate_pressure | 5 | possible_after_manual_review | no |

## Root-Cause Category Counts
- duplicate pressure: 8
- provenance weakness: 0
- insufficient independence: 1
- schema/field issue: 0
- pilot instability: 0
- other: 0

Raw rejection_reason split:
- `high_duplicate_pressure`: 7
- `independence_not_stable; high_duplicate_pressure`: 1

## Main Reading
- Duplicate pressure is the dominant root cause: all 8 rejects sit in `high_title_similarity` dedup families with group sizes from 5 to 25.
- Provenance weakness is not a rejection driver here: all 8 rejects still have `provenance_strength=strong`.
- Pilot instability is not a rejection driver here: all 8 rejects still have `pilot_status=stable_success`.
- Only one reject adds a second blocking factor beyond duplicate pressure: `BULK_00192` also has unstable independence (`pilot_independence_level=unclear`, `taxonomy_confidence=needs_review`).

## Potentially Recoverable After Manual Review
- `BLK_00011`: duplicate-family representative candidate only; could be rescued if manual dedup-family review confirms it is the best canonical representative.
- `BULK_00082`: duplicate-family representative candidate only; could be rescued if manual dedup-family review confirms it is the best canonical representative.
- `BLK_00003`: duplicate-family representative candidate only; could be rescued if manual dedup-family review confirms it is the best canonical representative.
- `BLK_00001`: duplicate-family representative candidate only; could be rescued if manual dedup-family review confirms it is the best canonical representative.
- `BLK_00010`: duplicate-family representative candidate only; could be rescued if manual dedup-family review confirms it is the best canonical representative.
- `BULK_00208`: duplicate-family representative candidate only; could be rescued if manual dedup-family review confirms it is the best canonical representative.
- `BULK_00301`: duplicate-family representative candidate only; could be rescued if manual dedup-family review confirms it is the best canonical representative.

## Permanently Excluded From Canonical Update
- `BULK_00192`: Independence is already flagged as unclear, and the selected representative sits inside a high-title-similarity duplicate family; this is not a stable canonical base candidate.

## Audit Judgment
- Recoverable after manual review: 7
- Permanently exclude from canonical update: 1
- Extra human review is still required because the recoverable set is blocked specifically by family-level dedup adjudication.
