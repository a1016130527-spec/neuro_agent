# Three-X Acquisition Targets

- This stress test scales family-aware acquisition pressure to roughly `3x` the prior working budget and then measures how much of that pressure survives post-filtering into real paper-grade scorable inventory.

## Multipliers

| family_or_track | harvest_multiplier | resolve_multiplier | download_budget_multiplier | post_filter_target | scorable_target_contribution |
| --- | ---: | ---: | ---: | ---: | ---: |
| roi_quant | 3 | 3 | 3 | 18 | 6 |
| annotation | 3 | 3 | 3 | 36 | 12 |
| lateralization | 3 | 3 | 3 | 30 | 10 |
| network_report formal subbenchmark expansion | 3 | 3 | 3 | 40 | 10 |
| recovery bounded expansion | 3 | 3 | 3 | 30 | 6 |

## Interpretation

- `3x` here means broader harvest, broader resolve, and broader download selection relative to the earlier default family-aware loops.
- It does **not** mean blindly accepting all downloads into benchmark inventory.
- Final judgment is based on post-filter results:
  - validation
  - provenance
  - duplicate pressure
  - review risk
  - gold / scorer / export eligibility
