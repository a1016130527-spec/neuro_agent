# Manifest Backfill Delta v4

This update creates sidecar v4 manifests from taxonomy-enriched v3 without overwriting v3.

## Outputs

- `benchmarks/manifests/master_manifest_taxonomy_enriched_v4.csv`
- `benchmarks/manifests/eval_unit_manifest_taxonomy_enriched_v4.csv`
- `reports/manifest_backfill_audit_v4.csv`
- `docs/manifest_backfill_delta_v4.md`

## Added Fields

- `study_design`
- `group_comparison`
- `comparison_axis`
- `analysis_type`
- `aggregation_level`
- `lesion_focus`
- `backfill_source`
- `backfill_confidence`
- `backfill_method`

## Overall Backfill Status

- Base cases processed: `220`
- Needs manual review after backfill: `0`
- Confidence counts: `high=125`, `medium=95`, `low=0`
- Method counts: `manual=6`, `rule=214`, `inferred=0`, `unknown=0`

Unknown-value counts after backfill:
- `study_design`: `0`
- `group_comparison`: `0`
- `comparison_axis`: `2`
- `analysis_type`: `0`
- `aggregation_level`: `0`
- `lesion_focus`: `0`

## Priority Coverage

- `annotation` rows backfilled: `30`
- `lateralization` rows backfilled: `30`
- `meta_derived` canonical rows: `1`
- `case_control / group_comparison` canonical rows in v3: `0`

## Resolution Summary

- Group comparison confirmed by field backfill: `0`
- Group comparison resolved as real non-group absence: `6`
- Group comparison still unknown: `0`
- Meta-derived confirmed by field backfill: `2`
- Primary lesion cases confirmed by field backfill: `42`
- Task-condition stat-like cases confirmed by field backfill: `94`

## Interpretation

- This v4 pass mainly upgrades semantic fields around design, comparison axis, and analysis provenance.
- It does not reinterpret target counts as current coverage and does not overwrite taxonomy labels from v3.
- For `case_control / group_comparison`, the reviewed `_vs_` filename cases remain non-group after field backfill; this is treated as real absence, not just missing manifest structure.
- For `meta_derived`, the existing ALE/meta cases now carry explicit `study_design`, `analysis_type`, and `aggregation_level` values, so they are no longer represented only by keyword-style evidence.
