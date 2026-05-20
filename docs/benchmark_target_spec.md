# Benchmark Target Spec

## Purpose

This document defines the target benchmark plan for subsequent benchmark work in this repository. It is a planning spec, not a claim about the repository's current state.

All later benchmark analysis and changes must distinguish between:

- `atlas150 main benchmark`
- `current base case pool`
- `current eval unit pool`
- `target benchmark plan`

## Target Benchmark State

The target benchmark plan is:

- `500` independent base cases
- `300` derived cases
- `800` eval units

These numbers describe the intended future target state of the benchmark. They do not describe the current repository contents unless confirmed by explicit repository statistics.

## Task Family Targets

| task_family | target_base | target_derived | target_eval | notes |
| --- | ---: | ---: | ---: | --- |
| `roi_quant` | 140 | 40 | 180 | target plan |
| `annotation` | 100 | 70 | 170 | target plan |
| `lateralization` | 100 | 70 | 170 | target plan |
| `network_report` | 80 | 60 | 140 | target plan |
| `recovery` | 80 | 60 | 140 | target plan |
| `TOTAL` | 500 | 300 | 800 | target plan |

## Use-Case Coverage Targets

The following targets are coverage goals on the base-case dimension. They are minimum coverage constraints, not mutually exclusive partitions.

| use_case_family | target_base_min | notes |
| --- | ---: | --- |
| `task_fmri / stat / contrast-like` | 120 | base-case minimum |
| `case_control / group_comparison` | 80 | base-case minimum |
| `meta_derived` | 50 | base-case minimum |
| `single_case / lesion_oriented` | 70 | base-case minimum |
| `roi_table` | 60 | base-case minimum |
| `morphometry / roi_matrix / derived_morphometry` | 60 | base-case minimum |

## Definitions

- `base case`: an independent source case that counts toward the target pool of `500` independent base cases.
- `derived case`: a non-independent case created from a base case or eval-unit derivation rule for stress, robustness, alternate prompting, or other controlled expansion purposes. A derived case does not count as an additional independent base case.
- `eval unit`: an executable evaluation unit in the eval manifest. Eval units include base units and derived units. Therefore `eval units = base units + derived units`.

## What Is Target Plan vs Current State

### Target Plan Numbers

The following are planning constraints defined by this spec:

- total target: `500` base, `300` derived, `800` eval
- task-family targets listed above
- use-case coverage minima listed above

These values must be treated as normative planning targets for future work.

### Current-State Numbers

The following must be obtained by repository statistics and must not be assumed from this spec:

- current size of the base case pool
- current size of the derived case pool
- current size of the eval unit pool
- current task-family distribution
- current use-case-family coverage
- current runnable/scorable subset counts

If any current-state number is needed, it must be computed from repository artifacts such as manifests, configs, case registries, or generated audit reports.

## Canonical Distinctions

### `atlas150 main benchmark`

`benchmarks/configs/atlas150.case_ids.txt` is a named benchmark/config object in the repository. It is not equivalent to the full target benchmark plan.

### `current base case pool`

The current base case pool is the set of repository cases that currently qualify as independent source cases under the active manifests/configs. Its size must be computed from repository data and must not be replaced by target numbers.

### `current eval unit pool`

The current eval unit pool is the set of executable eval units currently present in the eval-unit manifest(s), for example the current `v3_500` manifest if that is the active working object. Its size must be computed from repository data and must not be relabeled as the final benchmark target.

### `target benchmark plan`

The target benchmark plan is the future-state objective defined in this document:

- `500` independent base cases
- `300` derived cases
- `800` eval units

## Repository Objects That Must Not Be Confused

Examples of repository objects that must remain distinct:

- `benchmarks/configs/atlas150.case_ids.txt`
- `benchmarks/configs/eval_unit_expansion_v3_500.json`
- `benchmarks/manifests/data500.csv`
- any current runtime manifest or master manifest
- this spec: `docs/benchmark_target_spec.md`

The existence of names such as `atlas150` or `v3_500` does not by itself establish the final benchmark target or the current validated state.

## Forbidden Conflations

The following statements are forbidden unless backed by explicit repository statistics and phrased correctly:

- saying `500 eval units` means `500 independent cases`
- saying `atlas150` is the same thing as the target benchmark
- saying a current manifest size is the final benchmark goal
- saying the target plan is already the current repository state
- saying the current repository state is the final intended benchmark scope
- collapsing `base case pool`, `eval unit pool`, and `target benchmark plan` into one number
- treating existing `150 / 220 / 500` numbers in the repository as interchangeable

## Wording Guardrails

Use wording like:

- `target benchmark plan = 500 base / 300 derived / 800 eval`
- `current repository state must be computed separately`
- `atlas150 is an existing benchmark/config subset, not the final target plan`
- `eval-unit counts are not identical to independent base-case counts`

Avoid wording like:

- `the benchmark currently has 500 independent cases`
- `v3_500 proves the benchmark target is already complete`
- `atlas150 is the benchmark`
- `500 eval units = 500 base cases`

## Codex Working Rules

- Before any gap analysis is completed, do not rewrite README or paper-facing benchmark claims.
- Do not present target-plan numbers as current repository facts.
- Do not shrink current repository state into the final benchmark narrative without explicit analysis.
- All subsequent benchmark tasks must cite this file: `docs/benchmark_target_spec.md`.
- All later planning or implementation must start from `current state vs target plan` gap analysis.
- Do not modify manifests, runners, gold data, scorers, or public-facing benchmark wording solely to force consistency with this target spec.
