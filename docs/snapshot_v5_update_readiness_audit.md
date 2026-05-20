# Snapshot V5 Canonical Update Readiness Audit

这份审计只判断 snapshot v5 是否达到 canonical update 门槛，不执行任何 canonical update。

## Headline
- Candidate pool: 104 ingestion-ready + 8 rejection/hold
- Candidate lane split: annotation=38, case_control/group_comparison=29, lateralization=33, meta_derived=4
- Source composition: source_group neurovault=104, source_db neurovault=104
- Followup still open on 99 of 104 candidates

## Gate Judgment
- duplicate_review: fail
  Evidence: 104 candidates include 79 medium-duplicate-risk and 5 high-duplicate-risk rows; 19 candidate dedup groups still rely on high_title_similarity; 8 rejects are blocked by duplicate pressure.
  Blocker: Family-level duplicate adjudication is still open, especially for case_control and a few annotation/lateralization clusters.
  To clear: Clear the 8 current rejection families, resolve the 5 high-risk candidate families, and reduce the unreviewed lane-level duplicate backlog before updating broadly.
- provenance: partial
  Evidence: All 104 ingestion-ready candidates are labeled provenance_strength=strong and all 8 rejects are also strong-provenance holds.
  Blocker: 4 meta-derived candidates still carry explicit provenance spot-check followup, so provenance is not uniformly closed for every lane.
  To clear: Close the remaining meta-derived provenance spot checks and keep provenance-complete evidence in the eventual canonical patch.
- lane_coverage_balance: partial
  Evidence: Candidate lanes are annotation=38, case_control/group_comparison=29, lateralization=33, meta_derived=4; v4 still reports case_control=0 canonical and meta_derived=1 canonical base case.
  Blocker: The proposed update pool is heavily concentrated in three lanes while meta_derived remains tiny and case_control still needs semantic hardening.
  To clear: Before a larger update, either widen the lane mix or intentionally keep the patch small and scoped to the lanes with closed followup.
- source_composition: fail
  Evidence: All 104 candidates come from source_group=neurovault and source_db=neurovault; only source_manifest_origin varies (gap_closing=38, blocker_recovery=34, bulk_acquisition=32).
  Blocker: The batch is still a single-source expansion, so a large canonical update would deepen source concentration rather than diversify it.
  To clear: Keep any update narrowly scoped, or bring in cross-source candidates before attempting a broader canonical change.
- case_id_schema_manifest_stability: pass
  Evidence: Candidate-side required fields are complete across 104/104 rows; overlaps with current v4 canonical are 0 by source_url, sha256, and local_source_path; optional blanks remain only in group_comparison(2) and comparison_axis(3).
  Blocker: None on required fields; only minor optional sparsity remains.
  To clear: Preserve current field completeness and keep canonical insertion keyed off the same stable identifiers.
- pilot_evidence: pass
  Evidence: Pilot is fully closed-loop (baseline/neuroagent/gold/scorer/export all true), failure_count=0, and family-level results are stable: annotation n=62 failed=0 export=success neuroagent_mean=0.352895; lateralization n=40 failed=0 export=success neuroagent_mean=0.950000; roi_quant n=10 failed=0 export=success neuroagent_mean=0.303687.
  Blocker: Pilot evidence is broad enough for controlled promotion, but it does not by itself close duplicate or lane-review governance gaps.
  To clear: Use pilot evidence as support for a narrow promotion only after governance blockers are cleared.
- update_mode_decision: partial
  Evidence: Current pack supports no direct broad insertion. Among 104 candidates, only 5 have empty required_followup; 99 still carry explicit lane/provenance/gold followup. Rejection backlog is 8.
  Blocker: Broad readiness is blocked by duplicate review, single-source concentration, and unresolved lane followup.
  To clear: Choose among: do not update broadly; if updating at all, restrict to the tiny subset with closed followup and reviewed duplicate risk. Large-step update should remain off the table.

## Update Mode Decision
- `不更新`: fully defensible right now, because broad duplicate review and lane followup are still open.
- `小步 update`: conditionally defensible, but only for a very small reviewed subset with closed followup.
- `大步 update`: not defensible right now.

## Why Broad Readiness Is Still Missing
- Duplicate governance is still open: 8 rejects are duplicate-pressure holds, 5 accepted candidates still carry high duplicate risk, and 19 accepted candidate groups use `high_title_similarity` dedup logic.
- Lane followup is still open on 99 candidates: annotation gold prep dominates the annotation lane, lane-level review dominates case_control and lateralization, and provenance spot checks remain for meta_derived.
- Source composition is still single-source: all 104 candidates are from NeuroVault, so a large update would deepen source concentration.

## What Is Already Strong
- Provenance is generally strong: 104/104 candidates are marked `provenance_strength=strong`.
- Schema stability is strong: required candidate-side fields are complete and no direct overlap with current v4 canonical was found by source_url / sha256 / local_source_path.
- Pilot evidence is strong enough to support a controlled step: closed-loop status is fully green and family-level exports all succeeded.

## Overall Conclusion
- Overall readiness: not ready for a large canonical update.
- Small-step readiness: yes, but only as a narrow, explicitly reviewed patch.
- Default recommendation: do not update broadly; clear the top governance gates first.
