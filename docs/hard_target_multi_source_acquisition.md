# Hard-Target Multi-Source Acquisition

This stage is explicitly optimized for target attainment before conservative pruning.

## Hard Targets

- Total eval objects: `500-800`
- Total paper-grade scorable: `400-600`
- `roi_quant`: `150`
- `annotation`: `100`
- `lateralization`: `100`
- `network_report`: `50`
- `recovery`: `20`

## Default Policy

- Default stance: expand candidate pool first, dedup and formalize later.
- Duplicate risk is not a stop condition.
- High review load is not a stop condition.
- Low marginal scorable gain in one round is not a stop condition.
- Download volume may expand to `2x`, `3x`, or `5x` of earlier plans.

## Escalation Policy

- `round1`: `2x`
- `round2`: `3x`
- `round3`: `5x`
- `round4+`: source switch + keyword expansion + broader project-level / collection-level harvest

## Required Family Tracking

Each round must record, per family:

- `current_scorable`
- `target_scorable`
- `remaining_gap`
- `acquisition_priority`
- `preferred_sources`
- `fallback_sources`
- `blocker_type`

## Round Contract

Every hard-target round must run:

1. current truth refresh
2. multi-source harvest
3. pre-download dedup gate
4. aggressive resolve
5. enlarged bulk download
6. validation
7. scorable eligibility check
8. scorable promotion
9. family target recount
10. source exhaustion audit

Stop only if all family targets are met, or after real cross-source / cross-keyword / cross-pool widening still shows no growth path.
