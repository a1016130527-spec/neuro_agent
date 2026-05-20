# NeuroVault Wave1 Harvest

This document records the sidecar-only NeuroVault wave1 acquisition harvest.

## Purpose

- Prioritize current acquisition gaps in this fixed order: `case_control / group_comparison`, `annotation`, `lateralization`, `meta_derived`.
- Avoid treating filename-only contrast markers as case-control evidence.
- Keep outputs in sidecar registries and candidate manifests only.

## Command

```bash
python benchmarks/scripts/harvest_neurovault_wave1.py --mode seed --limit-per-query 20 --max-per-family 18 --download-limit 10
```

## Output Summary

- Total candidates: 49
- Resolved candidates: 49
- Downloaded candidates: 9
- High-priority candidates: 19

## Use-Case Family Counts

- case_control / group_comparison: 18
- annotation: 12
- lateralization: 18
- meta_derived: 1

## Unresolved Reason Distribution

- none

## Notes

- Candidate registry is a review queue, not the benchmark manifest.
- Download batch favors resolved, higher-score candidates while preserving the fixed acquisition priority order.
- `needs_manual_review=true` should be reviewed before any manifest integration.
