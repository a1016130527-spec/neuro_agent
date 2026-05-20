# Scorable Expansion Targets

- Total case / eval-object target band: `500-800`
- Scorable case target band: `400-600`
- This file tracks paper-grade scorable inventory targets, not canonical manifest totals and not sidecar candidate volume.

## Family Minimums

| family | current_confirmed_scorable | target_scorable_min | remaining_gap | acquisition_needed | gold_needed | scorer_needed | export_needed | review_needed |
| --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| roi_quant | 90 | 150 | 60 | conditional | yes | no | no | yes |
| annotation | 30 | 100 | 70 | likely | yes | no | no | yes |
| lateralization | 30 | 100 | 70 | likely | yes | no | no | yes |
| network_report | 6 | 50 | 44 | yes | yes | no | partial | yes |
| recovery | 4 | 20 | 16 | conditional | yes | no | partial | yes |

## Interpretation

- `current_confirmed_scorable` means already backed by scored, schema-valid, exportable evidence in the repo.
- `review_needed` remains `yes` whenever duplicate adjudication, family stabilization, or bounded-only evidence still prevents direct paper-scale counting.
- `network_report` and `recovery` stay in target scope, but they are not allowed to inherit paper-grade status from bounded smoke runs without explicit audit.
