# Use-Case Taxonomy Boundary Report

This report summarizes evidence strength for each use-case family and highlights where gap analysis should remain conservative.

## 1. Evidence Strength Summary

| use_case_family | strong | medium | weak | total_candidates |
| --- | ---: | ---: | ---: | ---: |
| `task_fmri / stat / contrast-like` | 61 | 88 | 0 | 149 |
| `case_control / group_comparison` | 0 | 0 | 6 | 6 |
| `meta_derived` | 2 | 0 | 0 | 2 |
| `single_case / lesion_oriented` | 42 | 7 | 0 | 49 |
| `roi_table` | 39 | 0 | 0 | 39 |
| `morphometry / roi_matrix / derived_morphometry` | 28 | 0 | 0 | 28 |

## 2. Strong vs Weak Coverage

Strong evidence present:
- task_fmri / stat / contrast-like
- meta_derived
- single_case / lesion_oriented
- roi_table
- morphometry / roi_matrix / derived_morphometry

Only weak/medium evidence:
- case_control / group_comparison

Currently almost absent (no evidence):
- None

## 3. Gap Analysis Numbers That Should Stay Conservative

- case_control / group_comparison: keep current counts as conservative lower bounds until manual review or explicit labeling is added.
- meta_derived: keep current counts as conservative lower bounds until manual review or explicit labeling is added.

## 4. Numbers That Can Be Upgraded From Lower Bound

- roi_table: strong evidence exists for a material subset; counts can be reported as evidence-based (not just lower bound), with explicit mapping rules.
- morphometry / roi_matrix / derived_morphometry: strong evidence exists for a material subset; counts can be reported as evidence-based (not just lower bound), with explicit mapping rules.
- single_case / lesion_oriented: strong evidence exists for a material subset; counts can be reported as evidence-based (not just lower bound), with explicit mapping rules.

## 5. Audit: case_control / group_comparison

Confirmed lower bound: 0 (strong evidence).
Probable additional candidates: 0 (medium evidence).
Weakly inferred candidates: 6 (weak evidence; likely task contrasts).
Unsupported / absent: 214 (no evidence under current rules).
Interpretation: contrast-style filenames exist (weak evidence), but explicit group-comparison language is rare. The current shortfall is driven by missing explicit labeling plus potential true scarcity of group-comparison cases.

## 6. Audit: meta_derived

Confirmed lower bound: 2 (strong evidence).
Probable additional candidates: 0 (medium evidence).
Weakly inferred candidates: 0 (weak evidence).
Unsupported / absent: 218 (no evidence under current rules).
Interpretation: explicit meta-analysis indicators are rare. Current evidence suggests real scarcity plus limited labeling; strong evidence exists only where ALE/meta keywords are explicit.
