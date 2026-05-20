# Acquisition Wave 1 Plan

This is a sourcing-only plan derived from the wave-1 acquisition priorities.

It does not download data, does not modify any main manifest, and does not count any candidate as confirmed current coverage.

## Ordering

1. `case_control / group_comparison`
2. `annotation`
3. `lateralization`
4. `meta_derived`

## Queue Design

- Each queue row represents a likely source class or dataset lane, not an already accepted benchmark case.
- The target is independent base-case sourcing first, not derived variants and not perturbation duplicates.
- Candidate classes were chosen to maximize probability of closing the largest real gaps identified in snapshot v4.

## Queue Outputs

- `reports/case_control_sourcing_queue.csv`
- `reports/annotation_sourcing_queue.csv`
- `reports/lateralization_sourcing_queue.csv`
- `reports/meta_derived_sourcing_queue.csv`
- `reports/acquisition_wave1_master_queue.csv`

## Directional Guidance

- `case_control / group_comparison`: highest priority because current canonical coverage is still zero and taxonomy review indicates true absence rather than a field-only issue.
- `annotation`: next because it is one of the thinnest task families and can absorb both public stat maps and clinically meaningful lesion-oriented cases.
- `lateralization`: next because it is equally thin and benefits from hemisphere-aware lesion and ROI sources that are likely to remain independent base cases.
- `meta_derived`: fourth because schema support now exists, so the remaining problem is actual source scarcity.

## Guardrails

- Do not promote `_vs_` filename candidates to `case_control / group_comparison` without explicit group semantics.
- Do not count public or internal perturbation variants as new independent base cases.
- Prefer candidate sources with explicit provenance and independent-study semantics over convenient but ambiguous files.
- Keep registry-backed already-staged public assets separate from newly sourced candidates; this queue is about likely acquisition lanes, not current inventory.
