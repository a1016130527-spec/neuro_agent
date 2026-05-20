# Gap-Closing Targets

These targets define the minimum approved sidecar counts for the acquisition loop.

## Approved Minimum Targets

- `case_control / group_comparison`: `80`
- `annotation`: `70`
- `lateralization`: `70`
- `meta_derived`: `50`

## Interpretation

- These are `approved sidecar` targets only.
- They do not change canonical current benchmark counts.
- The loop is allowed to download with redundancy and then filter through validation and approval.

## Lane Strategy

- `case_control / group_comparison`: keep NeuroVault-first, prefer explicit patient/control or disease/healthy group semantics, and continue to suppress weak `_vs_` heuristics.
- `annotation`: widen recall inside NeuroVault and allow more likely-useful static maps into download batches.
- `lateralization`: widen recall inside NeuroVault with emphasis on hemisphere-informative and bilateral cues.
- `meta_derived`: keep `OSF-first with selective fallback`; continue using NeuroVault and external OSF in parallel, while keeping Zenodo/Figshare downgraded.

## Loop Stop Rules

The loop may stop a lane only when one of the following is true:

1. the lane has reached its approved minimum target
2. the lane has produced zero new approvals in two consecutive waves
3. the lane is audited as exhausted, mostly non-downloadable, or mostly duplicate
