# NeuroVault Wave1 Review Summary

This review pass audits the wave1 NeuroVault sidecar harvest without writing any candidate directly into confirmed current coverage.

## Core Answers

1. Of the 18 `case_control / group_comparison` high-priority candidates, `4` are strong enough to treat as true `group_comparison` independent-base candidates.
2. The single strong `meta_derived` hit is stable enough to keep: it explicitly states Stouffer combination over four study collections, so it is worth retaining, but it does not solve the lane by itself.
3. Of the 9 downloaded assets, `6` are worth moving into the next candidate-manifest audit stage.
4. The best next move is to first route the approved candidates into the snapshot v5 preparation flow, then tighten the meta-derived search strategy rather than blindly expanding harvest volume.

## Case-Control Review

- Total reviewed in this lane: 18
- `approve`: 4
- `derived_only`: 6
- `reject`: 8
- Approved independent-base set: `NVW1_00066`, `NVW1_00027`, `NVW1_00039`, `NVW1_00040`.
- The resting-state seed maps from collection 145 are explicit group contrasts but are better treated as seed-series derivatives from one cohort, not canonical base additions.
- The biomarker and symptom correlation maps from the same collection are rejected for this lane because they are within-patient covariate analyses, not between-group maps.

## Meta-Derived Review

- Reviewed `meta_derived` candidates: 1
- Retained for further audit: 1
- `NVW1_00077` is worth keeping as a candidate because its description encodes multi-study aggregation directly rather than relying on `_ALE_` or filename-only signals.
- It still needs follow-up provenance checking at manifest-ingestion time because the collection title is generic and the lane remains extremely sparse.

## Downloaded Asset Audit

- Worth next candidate-manifest audit: 6
- Recommended ingress set: `NVW1_00027`, `NVW1_00039`, `NVW1_00040`, `NVW1_00024`, `NVW1_00025`, `NVW1_00077`.
- Sidecar-only downloads: `NVW1_00001`, `NVW1_00002`.
- Reject from ingress: `NVW1_00010`.
- No direct image-id duplicate with the current v4 manifest was found for the downloaded assets, but the Hashimoto trio and the left/right motor pair still carry medium near-duplicate risk within their own study bundles.
