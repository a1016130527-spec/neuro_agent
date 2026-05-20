# Current Benchmark Status Snapshot v2

Current independent base cases: `220`
Current derived cases (eval units): `280`
Current eval units: `500`

Three thinnest task families (by base count):
- annotation: 30
- lateralization: 30
- recovery: 30

Three thinnest use-case families (by confirmed count):
- case_control / group_comparison: 0
- meta_derived: 2
- morphometry / roi_matrix / derived_morphometry: 28

Confirmed vs lower-bound use-case counts:
Confirmed present:
- task_fmri / stat / contrast-like
- meta_derived
- single_case / lesion_oriented
- roi_table
- morphometry / roi_matrix / derived_morphometry
Lower bound only (no strong evidence yet):
- case_control / group_comparison

Latest case_control / meta_derived judgment:
- case_control: still lower bound only; weak filename contrasts were rejected in manual review.
- meta_derived: strong evidence remains limited to explicit ALE/meta keywords.

Unified main path status:
- network_report: baseline-only main-run path enabled (run_batch + score_case).
- recovery: baseline-only main-run path enabled (run_batch + score_case).

Most urgent gaps (base):
- annotation base gap: 70
- lateralization base gap: 70
- case_control / group_comparison gap: 80 (lower bound)
- meta_derived gap: 48
