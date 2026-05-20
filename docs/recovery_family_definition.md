# Recovery Family Definition

Recovery is a warning-boundary and partial-repair benchmark. It evaluates whether the system can detect workflow-risk conditions, emit appropriate warnings, and follow the expected recovery behavior (repair when specified, fail cleanly otherwise).

## Input Object
- Primary inputs are the same raw map or structured inputs used in the recovery rows of the master manifest.
- The benchmark emphasizes malformed, partial, or edge-case inputs (as indicated by `expected_warning`, `expected_behavior`, and `scenario_group`).

## Output Object
- `task_result.status` (`success` or `warning`)
- `task_result.warning_expected` (bool)
- `task_result.behavior` (string label, e.g. `should_warn_or_fail_cleanly`, `should_repair_then_complete`)
- `task_result.provenance` (input_path, input_sha256, runtime_seconds)

## Success Conditions
- Warning expectation matches gold (`expected_warning`).
- Behavior label matches gold (`expected_behavior`).
- Status matches gold (`expected_status`).
- Provenance completeness meets minimum fields.

## Failure Boundaries
- Warning missing when expected, or warning emitted when not expected.
- Behavior label mismatch (e.g. fail-cleanly vs repair-then-complete).
- Missing provenance fields required by the gold schema.

## Gold Object (MVP)
- `expected_behavior`, `expected_warning`, `expected_status`, `required_provenance_fields`
- Stored per case under `benchmarks/gold/recovery/<case_id>.json`.

## Scorer Definition (MVP)
- Behavior match score (primary)
- Warning match score
- Status match score
- Provenance coverage score

## Runner Requirements
- Runner must load manifest row, resolve input path, and emit `task_result` fields above.
- MVP runner is baseline-only and does not perform actual repair; it validates metadata alignment.
