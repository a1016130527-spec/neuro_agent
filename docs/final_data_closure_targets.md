# Final Data Closure Targets

- Total case / eval-object target band: `500-800`
- Paper-grade scorable target band: `400-600`
- This closure pass is optimized for real scorable conversion, not raw candidate growth.

## Family Targets

| family | current_scorable | target_scorable_min | remaining_gap | major_blocker |
| --- | ---: | ---: | ---: | --- |
| roi_quant | 93 | 150 | 57 | provenance + duplicate/review |
| annotation | 67 | 100 | 33 | duplicate + review/independence |
| lateralization | 61 | 100 | 39 | duplicate + review/independence |
| network_report | 6 | 50 | 44 | coverage + gold + export |
| recovery | 4 | 20 | 16 | coverage + gold + export |

## Closure Order

1. Promotion from already scored / exportable objects.
2. Review closure and provenance closure on near-scorable sidecar objects.
3. Targeted acquisition only where local post-closure gaps still remain material.
4. Formal network/report and recovery slice assembly attempts with explicit blocker accounting.
