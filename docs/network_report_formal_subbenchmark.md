# Network Report Formal Subbenchmark

- Designed network/report pool in current master manifest: `40`
- Confirmed scorable now: `6`
- Target minimum for formal paper-grade subbenchmark: `50`
- Remaining gap to target: `44`
- Current result is still a bounded confirmed slice, not a paper-scale formal family.

## Blockers
- coverage_shortage:missing_local_input: 34
- gold_shortage: 34
- export_contract_only_bounded: 34

## Readiness

- `included_now`: 6
- `blocked`: 34
- Main hard blocker is not scorer logic; it is local coverage plus gold/export maturity outside the bounded slice.
