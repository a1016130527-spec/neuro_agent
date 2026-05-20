# Manifest Field Upgrade Plan

## Scope

This plan is based on:

- `docs/current_benchmark_status_snapshot_v3.md`
- `docs/taxonomy_review_delta.md`
- `reports/base_case_taxonomy_adjudication_v2.csv`
- `reports/benchmark_target_tracker_v3.csv`
- `reports/use_case_target_tracker_v3.csv`

This is a schema-upgrade proposal only. It does not modify any existing manifest, does not overwrite current labels, and does not treat target counts as current counts.

## Why A Field Upgrade Is Needed

The v3 snapshot and taxonomy review point to one primary failure mode: current taxonomy labels rely too heavily on `map_type`, filename tokens, and weak text cues, but the manifest does not encode the semantic axis needed to distinguish similar-looking cases.

Most important gaps:

1. `case_control / group_comparison` is still `0` confirmed while six `_vs_` candidates were manually rejected as task/stimulus contrasts rather than true between-group comparisons.
2. `meta_derived` is confirmed but sparse, and today depends on explicit ALE/meta keywords rather than a first-class field.
3. `task_fmri / stat / contrast-like` currently absorbs many stat-like maps because the manifest does not say what the comparison axis actually is.
4. `single_case / lesion_oriented` is partly recoverable from `map_type == lesion_label` or `dataset == ATLAS`, but that is still a proxy, not an explicit semantic declaration.

In short: the missing information is not just "more labels", but explicit fields for study design, comparison semantics, aggregation scope, and lesion primacy.

## Design Principles

- Keep values normalized and low-cardinality.
- Prefer fields that can be backfilled from existing manifest columns plus metadata/text heuristics.
- Make fields useful for both automatic backfill and human adjudication.
- Separate `what kind of study this is` from `what kind of map/analysis artifact this file is`.

## Proposed Fields

| field_name | purpose | allowed_values | example_values | applies_to | whether_required | backfill_difficulty | risk_if_missing |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `study_design` | Declare the source study design at a benchmark-case level. This is the top-level semantic anchor for taxonomy. | `within_subject_task`, `between_group_case_control`, `between_group_nonclinical`, `single_case`, `single_cohort_descriptive`, `longitudinal`, `meta_analysis`, `derived_reference`, `unknown` | `within_subject_task`, `between_group_case_control`, `single_case`, `meta_analysis` | all base cases | yes | medium | high |
| `group_comparison` | Make true between-group semantics explicit instead of inferring them from `_vs_` or contrast-like filenames. | `none`, `patient_vs_control`, `case_vs_control`, `clinical_subgroup_vs_subgroup`, `treated_vs_untreated`, `demographic_group_vs_group`, `other_between_group`, `unknown` | `patient_vs_control`, `treated_vs_untreated`, `none` | cases with any possible between-group interpretation; allow `none` elsewhere | yes | medium | high |
| `comparison_axis` | State what the dominant comparison is actually about so task contrasts are not confused with group contrasts. | `none`, `task_condition`, `subject_group`, `timepoint`, `hemisphere`, `roi_or_network`, `multivariate_pattern`, `unknown` | `task_condition`, `subject_group`, `hemisphere` | all stat-like, contrast-like, lateralization, longitudinal, and comparison-driven cases | yes | medium | high |
| `analysis_type` | Describe the analysis product that generated the artifact. This is the main stabilizer for `meta_derived` and `task_fmri / stat-like`. | `task_glm_contrast`, `resting_state_connectivity`, `seed_connectivity`, `structural_morphometry`, `lesion_segmentation`, `lesion_symptom_mapping`, `roi_summary`, `roi_matrix`, `network_derived`, `meta_analysis_cbma`, `meta_analysis_decoder`, `atlas_or_template_derivative`, `other`, `unknown` | `task_glm_contrast`, `meta_analysis_cbma`, `structural_morphometry`, `lesion_segmentation` | all base cases | yes | medium | high |
| `aggregation_level` | Capture whether the artifact reflects one subject, one study cohort, a between-group cohort contrast, or multi-study synthesis. | `single_subject`, `single_study_subject_aggregate`, `single_study_group_contrast`, `multi_study_meta`, `derived_structured_summary`, `unknown` | `single_subject`, `single_study_group_contrast`, `multi_study_meta` | all base cases | yes | low_to_medium | high |
| `lesion_focus` | Separate lesion-primary cases from generic abnormality/statistical maps with incidental lesion wording. | `primary_lesion`, `lesion_related_secondary`, `non_lesion`, `unknown` | `primary_lesion`, `non_lesion` | all cases; especially annotation, recovery, lesion-like stat maps | recommended | low_to_medium | medium |

## Field Definitions And Intended Use

### `study_design`

`study_design` should answer: what study pattern produced this case?

- `within_subject_task`: task or stimulus condition contrast within one study.
- `between_group_case_control`: clinical case-vs-control or patient-vs-control comparison.
- `between_group_nonclinical`: between-group comparison without case/control framing.
- `single_case`: single-subject or lesion-specific case framing.
- `single_cohort_descriptive`: descriptive cohort map with no explicit contrast.
- `longitudinal`: pre/post or repeated-measures design.
- `meta_analysis`: multi-study meta-analytic source.
- `derived_reference`: atlas/template/reference derivative rather than direct study output.
- `unknown`: fallback only when evidence is insufficient.

This field should be interpreted as case-level intent, not file format.

### `group_comparison`

`group_comparison` should answer: if there is a group comparison, what kind is it?

- `none` must be used explicitly for ordinary task contrasts and non-group cases.
- `unknown` should mean "group semantics suspected but unresolved", not "no group comparison".

This field prevents `_vs_` tokens from being over-interpreted.

### `comparison_axis`

`comparison_axis` should answer: what is being compared?

This is the missing bridge between `group_comparison` and `analysis_type`.

- `task_condition` covers the six reviewed rejects in the taxonomy review delta.
- `subject_group` is the explicit positive signal for case-control/group comparison.
- `timepoint` covers longitudinal pre/post designs.
- `hemisphere` helps isolate lateralization cases from stat-like files that also contain contrast structure.

### `analysis_type`

`analysis_type` should answer: what analytic workflow produced this artifact?

This is the strongest field for stabilizing `meta_derived`:

- `meta_analysis_cbma`: ALE/CBMA style coordinate-based meta-analysis.
- `meta_analysis_decoder`: Neurosynth/decoder-like derived maps.

It also prevents structural, lesion, ROI, and network products from being collapsed into a generic stat-like bucket.

### `aggregation_level`

`aggregation_level` should answer: what population scope is represented in the artifact?

- `single_subject` aligns naturally with many lesion-oriented and single-case examples.
- `single_study_group_contrast` distinguishes between-group cohort outputs from ordinary cohort summaries.
- `multi_study_meta` gives `meta_derived` an explicit non-keyword anchor.

### `lesion_focus`

`lesion_focus` should answer: is lesion information the primary semantic object?

This field is especially useful for cases that are currently caught only by dataset or keyword proxies.

## How These Fields Resolve The Key Taxonomy Boundaries

### 1. `case_control / group_comparison`

Recommended positive pattern:

- `study_design = between_group_case_control` or `between_group_nonclinical`
- `group_comparison != none`
- `comparison_axis = subject_group`
- `aggregation_level = single_study_group_contrast`

Recommended negative pattern:

- `comparison_axis = task_condition`
- `group_comparison = none`

Result:

- task/stimulus contrasts stop being counted as group comparisons
- true between-group studies become recoverable without relying on filename heuristics

### 2. `meta_derived`

Recommended positive pattern:

- `study_design = meta_analysis`
- `analysis_type in {meta_analysis_cbma, meta_analysis_decoder}`
- `aggregation_level = multi_study_meta`

Result:

- ALE/meta/Neurosynth cases become first-class, not keyword exceptions
- one can distinguish true meta-derived cases from ordinary single-study stat maps that merely look statistical

### 3. `task_fmri / stat-like`

Recommended positive pattern:

- `analysis_type = task_glm_contrast`
- `comparison_axis = task_condition`
- `group_comparison = none`
- `aggregation_level` usually `single_study_subject_aggregate` or `single_study_group_contrast`

Result:

- `task_fmri / stat / contrast-like` becomes explicitly task-driven rather than "anything stat-like"
- stat maps from meta-analysis, lesion workflows, or morphometry are less likely to be misbucketed

### 4. `single_case / lesion_oriented`

Recommended positive pattern:

- `study_design = single_case`
- `aggregation_level = single_subject`
- `lesion_focus = primary_lesion`
- `analysis_type in {lesion_segmentation, lesion_symptom_mapping}` when applicable

Result:

- lesion-oriented cases no longer depend only on `map_type == lesion_label` or `dataset == ATLAS`
- non-lesion statistical maps with incidental lesion wording can be held out for review instead of being promoted automatically

## Backfill Strategy

Recommended order:

1. Backfill `analysis_type`, `aggregation_level`, and `lesion_focus` from existing structured fields such as `map_type`, `dataset`, `task_family`, and source metadata.
2. Backfill `study_design` and `comparison_axis` from query text, notes, source file names, and source metadata.
3. Only assign non-`none` `group_comparison` when explicit group labels exist in metadata/text; otherwise use `none` or `unknown` conservatively.

Suggested backfill confidence policy:

- auto-fill when structured evidence is explicit
- human review when text cues conflict
- never upgrade `_vs_` filename cases to group comparison without explicit group-language evidence

## Minimal Adoption Recommendation

If only a minimal schema change is acceptable, the smallest viable bundle is:

1. `study_design`
2. `group_comparison`
3. `comparison_axis`
4. `analysis_type`

However, for stable downstream taxonomy maintenance, `aggregation_level` should be included in the same upgrade, and `lesion_focus` should be added as the lesion-oriented disambiguator.
