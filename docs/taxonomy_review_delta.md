# Taxonomy Review Delta

## Summary

- Reviewed 6 queued cases, all under `case_control / group_comparison`.
- Decisions: all rejected as group comparison; treated as task/stimulus contrasts without group semantics.

## case_control / group_comparison

- Label-weak vs true-missing: these queued items are not just missing labels; their queries indicate task-level contrasts, not group comparisons. This looks like real absence for these cases.

## meta_derived

- No meta_derived items in the manual review queue; prior strong evidence remains only the ALE/meta keyword cases.

## Field Recommendations

- Add a normalized `study_design` or `group_comparison` field (case-control, patient-vs-control, group comparison) in master manifest.
- Add explicit `analysis_type` tags for meta-derived sources (ALE/CBMA/Neurosynth) to avoid filename-only inference.
- Keep contrast tokens in filenames as weak signals only; do not use as group-comparison evidence without group labels.
