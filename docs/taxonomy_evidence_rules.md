# Taxonomy Evidence Rules

This document defines evidence-based rules used to adjudicate use-case taxonomy for the current base-case pool. It separates strong evidence, weak evidence, and items requiring manual review.

## Evidence Strength Levels

- `confirmed present`: strong evidence from explicit fields or validated metadata.
- `probable present`: medium evidence from structured but indirect signals.
- `weakly inferred`: weak evidence from filenames or loose text-only cues.
- `unsupported / absent`: no matching evidence in current repository metadata.

## task_fmri / stat / contrast-like

Strong evidence:
- neurovault mapping map_type indicates T/Z map
- filename or URL contains stat/contrast keywords (spmT, tstat, zstat, cope, beta, contrast, tmap, zmap)
Medium evidence:
- map_type in {stat_map, surface_map, grayordinate_map}
Weak evidence:
- query/notes contain generic task language without explicit contrast indicators
Manual review required:
- task vs baseline keywords that might represent stimulus contrasts rather than explicit task fMRI contrasts

## case_control / group_comparison

Strong evidence:
- explicit case-control or patient-vs-control language in query/notes/fit/caveats
Medium evidence:
- contrast token in filename plus group/control terms in query/notes/fit/caveats
Weak evidence:
- contrast token in filename alone (_vs_, -vs-, vs, minus); likely task contrast without group semantics
Manual review required:
- all filename-only contrast candidates should be manually verified

## meta_derived

Strong evidence:
- metadata mentions ALE, meta-analysis, Neurosynth, or CBMA
Medium evidence:
- filename contains ALE or meta tokens without supporting metadata
Weak evidence:
- implicit meta-like wording without explicit dataset evidence
Manual review required:
- any candidate not backed by explicit meta-analysis keywords should be manually reviewed

## single_case / lesion_oriented

Strong evidence:
- map_type == lesion_label
- dataset == ATLAS
Medium evidence:
- lesion/stroke/tumor keywords in query or notes
Weak evidence:
- lesion references implied by source category only
Manual review required:
- cases with lesion keywords but non-lesion map_type should be manually reviewed

## roi_table

Strong evidence:
- map_type == roi_table
Medium evidence:
- structured ROI JSON without explicit roi_table label
Weak evidence:
- ROI-like wording without structured map evidence
Manual review required:
- any case that lacks map_type == roi_table but is inferred from wording should be reviewed

## morphometry / roi_matrix / derived_morphometry

Strong evidence:
- map_type in {roi_matrix, derived_morphometry}
Medium evidence:
- structured matrix inputs without explicit map_type label
Weak evidence:
- morphometry wording without structured evidence
Manual review required:
- any case inferred from wording only should be manually reviewed

