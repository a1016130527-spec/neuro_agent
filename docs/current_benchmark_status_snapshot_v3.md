# Current Benchmark Status Snapshot v3

Current independent base cases: `220`
Current derived cases (eval units): `280`
Current eval units: `500`

Three thinnest task families (by current base count):
- annotation: 30
- lateralization: 30
- recovery: 30

Three thinnest use-case families (by confirmed count):
- case_control / group_comparison: 0
- meta_derived: 2
- morphometry / roi_matrix / derived_morphometry: 28

Confirmed vs lower-bound status:
- Confirmed current counts: independent base / derived / eval totals, task-family totals, source-group totals, and canonical task-by-use-case matrix counts from the enriched manifests.
- Confirmed use-case evidence counts: `confirmed` means strong evidence in `base_case_taxonomy_adjudication_v2.csv`.
- Lower-bound or incomplete use-case evidence: `probable` and `weak` remain weaker taxonomy evidence, and `case_control / group_comparison` remains lower bound only.

Use-case evidence status:
- Confirmed present: `task_fmri / stat / contrast-like`, `meta_derived`, `single_case / lesion_oriented`, `roi_table`, `morphometry / roi_matrix / derived_morphometry`.
- Lower bound only: `case_control / group_comparison`.

Latest case_control / meta_derived judgment:
- case_control / group_comparison: still `0` confirmed. Manual review rejected all `6` queued filename-only contrast candidates; current value remains a lower bound, not evidence of coverage.
- meta_derived: still sparse but confirmed. There are `2` strong adjudicated meta-derived labels, but only `1` canonical independent base case in the enriched manifest because one case canonicalizes to another primary use-case family.

Hardened unified main-path status:
- network_report: yes. Hardened unified main path is present for baseline + neuroagent runners, gold generation, scoring, aggregate output, and bounded unified paper export.
- recovery: yes. Hardened unified main path is present for baseline + neuroagent runners, gold generation, scoring, aggregate output, and bounded unified paper export.
- Remaining caveat: network_report still keeps a legacy sidecar fallback, and recovery still lacks a manuscript-final paper-table contract.

Most urgent three gaps:
- case_control / group_comparison: 80
- annotation: 70
- lateralization: 70

Gap movement vs v2:
- Acquisition priorities are materially unchanged: `case_control / group_comparison`, `annotation`, and `lateralization` remain the three largest base-coverage gaps.
- What did change is enablement status: `network_report` and `recovery` are no longer blocked at the hardened unified main-path layer, so those are no longer among the most urgent structural blockers in this snapshot.
