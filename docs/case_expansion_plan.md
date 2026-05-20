# Case Expansion Plan

This plan is based on snapshot v4, v4 task/use-case trackers, the taxonomy review delta, and the adjudication table.

It is an acquisition-priority plan only. It does not modify manifests, does not expand data immediately, and does not treat field cleanup as new case acquisition.

## Summary

- Highest-priority real acquisition lane: `case_control / group_comparison`.
- Highest-priority task families: `annotation` and `lateralization`.
- `meta_derived` remains a top acquisition lane because v4 field backfill already solved the schema problem; the remaining deficit is mostly real case scarcity.
- `task_fmri / stat / contrast-like` is not a current acquisition bottleneck because canonical current count already exceeds target; its main issue is semantic cleanup, not missing cases.

## Task-Family And Cross-Task Priorities

| item | rank | current | target | gap | field issue or true gap | likely sources | paper value | benchmark value | reason |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| `annotation` | 1 | 30 | 100 | 70 | true_case_gap | NeuroVault public stat maps; ATLAS lesion-style cases; curated internal hard cases | high | high | One of the two thinnest task families and still a top-three acquisition gap; more cases directly improve region-labeling robustness across stat maps and lesion-like maps. |
| `lateralization` | 2 | 30 | 100 | 70 | true_case_gap | ATLAS lesion cases; OASIS ROI tables and stat maps; internal bilateral hard cases | high | high | Also one of the two thinnest task families and a top-three acquisition gap; more cases are needed to cover bilateral ambiguity, hemisphere pairing failures, and lesion-vs-stat lateralization patterns. |
| `case_control / group_comparison` | 1 | 0 | 80 | 80 | true_case_gap | Clinical patient-vs-control NeuroVault maps; stroke/tumor group contrasts; public disease-control cohorts with explicit group labels | high | high | Highest uncovered semantic lane. Snapshot v4 and taxonomy review both show real absence rather than a recoverable labeling problem; the six reviewed `_vs_` candidates were all rejected as task-condition contrasts. |
| `meta_derived` | 3 | 1 | 50 | 49 | true_case_gap | ALE/CBMA maps in NeuroVault; Neurosynth-style decoder outputs; curated meta-analysis repositories | medium_high | high | Field normalization is already in place, so the remaining shortfall is mostly real scarcity. Only one canonical independent base case remains after v4 canonicalization. |

Interpretation:
- `annotation` and `lateralization` stay at the top because they are both thin task families and direct benchmark-facing gaps.
- `case_control / group_comparison` should override ordinary task-family ordering because snapshot v4 and taxonomy review both indicate real missing coverage, not merely weak labels.
- `meta_derived` is next because the field layer is now explicit; more cases are needed, not more schema work.

## Use-Case Priorities

| use_case | rank | current | target | gap | field issue or true gap | likely sources | paper value | benchmark value | reason |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| `case_control / group_comparison` | 1 | 0 | 80 | 80 | true_case_gap | Explicit patient-vs-control or case-vs-control maps from public clinical cohorts and NeuroVault | high | high | Largest use-case gap with zero canonical current coverage; snapshot v4 explicitly says field backfill does not justify any upward revision. |
| `meta_derived` | 2 | 1 | 50 | 49 | true_case_gap | ALE/CBMA public maps; Neurosynth/decoder outputs; curated meta-analysis map collections | medium_high | high | Still extremely sparse after v4. This is no longer mainly a field problem because `study_design/analysis_type/aggregation_level` now identify meta-derived cases explicitly. |
| `morphometry / roi_matrix / derived_morphometry` | 3 | 21 | 60 | 39 | true_case_gap | OASIS-derived morphometry tables; public structural cohort summaries; internal ROI-matrix hard cases | medium | high | Substantial confirmed gap remains even after canonical cleanup. Additional structured morphometry cases would diversify static network/report inputs without stressing task-fMRI semantics. |
| `roi_table` | 4 | 26 | 60 | 34 | true_case_gap | OASIS ROI JSON outputs; internal ROI summaries; public structured ROI exports | medium | high | This lane is fully confirmed under v4 fields but still materially under target. More structured ROI cases improve benchmark controllability and downstream network/recovery branching. |
| `single_case / lesion_oriented` | 5 | 42 | 70 | 28 | true_case_gap | ATLAS lesion cases; internal lesion labels; curated single-subject abnormality maps | medium | medium_high | Coverage is now strongly confirmed under v4 fields, but there is still a moderate true gap if the target remains 70. This should expand after higher-priority absent lanes are addressed. |
| `task_fmri / stat / contrast-like` | 6 | 130 | 120 | -10 | field_issue_primary_not_acquisition_gap | No immediate acquisition priority; focus on stricter semantic routing within existing stat-like pool | low | medium | This lane is already above target in canonical current count. The remaining issue is semantic cleanup for mixed stat-like cases, not shortage of independent cases. |

## What Field Cleanup Can Still Improve

- `task_fmri / stat / contrast-like`: semantic separation inside the existing pool can still improve confirmed counts, but this is not a shortage-driven acquisition priority.
- `case_control / group_comparison`: field cleanup is no longer the bottleneck for the reviewed candidates; explicit new independent group-comparison cases are required.
- `meta_derived`: explicit fields already exist in v4, so more progress now depends on adding real independent cases.

## Recommended Acquisition Order

1. Add truly explicit `case_control / group_comparison` cases with group labels in metadata or source text.
2. Expand `annotation` and `lateralization` with cases that also help the absent semantic lanes, especially clinical and lesion-related material.
3. Add `meta_derived` cases from ALE/CBMA/decoder sources until the lane is no longer effectively singleton.
4. Expand structured `morphometry / roi_matrix` and `roi_table` cases to strengthen network/report and structured-input coverage.
5. Only after that, continue broad `single_case / lesion_oriented` growth and optional cleanup of mixed `task_fmri / stat-like` semantics.

## Non-Goals

- Do not count field normalization as case acquisition.
- Do not assume filename contrast tokens imply group comparison.
- Do not prioritize `network_report` or `recovery` as acquisition blockers; snapshot v4 explicitly says they are enabled enough to stay outside the top acquisition-blocker set.
