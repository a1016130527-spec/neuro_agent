# Benchmark Gap Analysis

This document follows `docs/benchmark_target_spec.md` and keeps current repository facts separate from the target benchmark plan. All current-state numbers below are repository-derived; all target numbers come from `reports/benchmark_target_spec.csv`.

## 1. Task Family Gap

| task_family | current_base | target_base | gap_base | current_derived | target_derived | gap_derived | current_eval | target_eval | gap_eval |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `roi_quant` | 90 | 140 | 50 | 10 | 40 | 30 | 100 | 180 | 80 |
| `annotation` | 30 | 100 | 70 | 70 | 70 | 0 | 100 | 170 | 70 |
| `lateralization` | 30 | 100 | 70 | 70 | 70 | 0 | 100 | 170 | 70 |
| `network_report` | 40 | 80 | 40 | 60 | 60 | 0 | 100 | 140 | 40 |
| `recovery` | 30 | 80 | 50 | 70 | 60 | -10 | 100 | 140 | 40 |

Current total state is `220` independent base cases, `280` derived cases, and `500` eval units. Relative to the target plan, the repository is short by `280` base cases, `20` derived cases, and `300` eval units.

The largest task-family base deficits are `annotation` (`70` short) and `lateralization` (`70` short). `network_report` and `recovery` both remain structurally under target on eval coverage because current eval manifests are flat at `100` per family while the target plan requires `140` each.

## 2. Use-Case Coverage Gap

| use_case_family | current_base | target_base_min | gap_base | confidence | notes |
| --- | ---: | ---: | ---: | --- | --- |
| `task_fmri / stat / contrast-like` | 135 | 120 | -15 | `medium` | Proxy from base-case map_type in {stat_map, surface_map, grayordinate_map}; overlap allowed with other use-case families. |
| `case_control / group_comparison` | 0 | 80 | 80 | `low` | No direct normalized label exists in current manifests. Reported as a conservative lower bound only; likely undercounted until a dedicated use-case taxonomy is added. |
| `meta_derived` | 2 | 50 | 48 | `low` | Keyword-derived lower bound from explicit ALE/meta-style evidence in current repository metadata; likely incomplete. |
| `single_case / lesion_oriented` | 42 | 70 | 28 | `medium` | Union proxy: dataset == ATLAS or map_type == lesion_label on base cases. Intended as lesion-oriented/single-case coverage lower bound. |
| `roi_table` | 39 | 60 | 21 | `high` | Direct count from map_type == roi_table on base cases. |
| `morphometry / roi_matrix / derived_morphometry` | 28 | 60 | 32 | `high` | Direct grouped count from map_type in {roi_matrix, derived_morphometry} on base cases. |

Use-case coverage is uneven and partially under-labeled in the current manifests. Counts for `roi_table` and `morphometry / roi_matrix / derived_morphometry` are directly observable from `map_type`, while `case_control / group_comparison` and `meta_derived` are only lower-bound estimates because the current repository lacks a dedicated normalized use-case taxonomy.

The strongest current base coverage is `task_fmri / stat / contrast-like` at `135`, which already clears the target minimum of `120`. The weakest verified areas are `case_control / group_comparison` (current strong-evidence lower bound `0`) and `meta_derived` (`2`), both far below target and currently impossible to quantify cleanly without adding a standardized use-case labeling layer.

## 3. Gold/Scorer/Runner Gap

Current manifests assign runner/gold/scorer profiles across all `500` eval units: `run_batch` for all units, `consensus_gold_atlas`/`score_atlas_v2` for `300` atlas-centric units, `network_gold_v1`/`score_network_v2` for `100` network-report units, and `recovery_gold_v1`/`score_recovery_v2` for `100` recovery units.

Operationally, the repository is not yet aligned with that manifest-level picture. `benchmarks/scripts/run_batch.py` still rejects non-atlas-centric families and hard-codes `supports_scope = "atlas_centric_only"`. `benchmarks/docs/contracts.md` also states that benchmark v2 currently supports only `roi_quant`, `annotation`, and `lateralization`, with `network_report` and `recovery` explicitly out of scope.

The audit evidence points to an execution-readiness gap rather than a pure counting gap. In `benchmarks/reports/manifest_audit/manifest_case_audit.csv`, only `18` base cases have `gold_exists = 1`, only `18` have `score_exists = 1`, and only `18` cases are marked `public_auto_executed = 1`. By task family, current run-readiness is still mostly `candidate_needs_local_input_closure`, `runnable_after_access`, or `runnable_after_local_staging`, rather than an already-executed stable benchmark state.

This means the expanded benchmark is partially specified in manifests, but not yet operationally closed in runner scope, gold coverage, and scoring readiness.

## 4. Main Benchmark vs Expanded Benchmark Gap

`atlas150 main benchmark` currently refers to `benchmarks/configs/atlas150.case_ids.txt`, which contains `150` case IDs. That object is a repository subset and must not be confused with either the current full base pool (`220` cases in `legacy_base_case_manifest_220.csv`) or the target benchmark plan (`500` base / `300` derived / `800` eval).

The current expanded benchmark object is closer to `benchmarks/manifests/data500.csv`, which contains `500` eval units built from `220` base cases and `280` derived units. Even this expanded object still falls short of the target benchmark plan by `300` eval units and `280` independent base cases.

The key separation is therefore: `atlas150` is a subset benchmark/config, the `220` base-case pool is the current broader source-case pool, the `500` eval-unit manifest is the current expanded execution object, and the target plan is a future benchmark state that has not yet been reached.

## Places That Need Future Wording Updates But Must Not Be Updated Yet

- Paper-facing statements that imply the current benchmark is already complete at the target scale should not be changed until this gap analysis is the accepted baseline and current-state counting rules are stable.
- README statements that blur `atlas150`, the current base pool, and the current eval-unit pool should be updated only after the repository adopts this current-vs-target framing consistently in internal benchmark docs and reporting scripts.
- Any wording that turns `500 eval units` into `500 independent cases` remains unsafe and should not be propagated into public docs.
- Any wording that treats `network_report` and `recovery` as fully operational because they appear in the eval-unit manifest is premature while `run_batch.py` and `contracts.md` still encode atlas-centric-only behavior.
- The most likely future failure mode is copying target-plan numbers (`500 / 300 / 800`) into README or paper text before the current-state deficits and operational gaps are closed.
