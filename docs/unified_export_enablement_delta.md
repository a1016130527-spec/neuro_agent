# Unified Export Enablement Delta

## What Changed

- `benchmarks/scripts/summarize_run.py` now emits unified paper-export tables directly from main-run `scores/`, `aggregate_metrics.json`, and `case_index.csv`.
- `network_report` now exports `paper_ready_network_report_table.csv` from unified main-run outputs.
- `recovery` now exports `paper_ready_recovery_table.csv` from unified main-run outputs.
- `benchmarks/scripts/build_paper_data_fill_pack.py` now prefers unified main-run paper exports and only falls back to `network_report_quant` when no unified network table exists.
- `benchmarks/scripts/run_batch.py` now preserves the resolved `supports_scope` in `aggregate_metrics.json` instead of hard-coding atlas-only scope.

## Current Export Read Paths

- Unified now in use:
  - `summarize_run.py` -> `paper_ready_network_report_table.csv`
  - `summarize_run.py` -> `paper_ready_recovery_table.csv`
  - `build_paper_data_fill_pack.py` -> prefers `benchmarks/runs/*/paper_exports/paper_ready_network_report_table.csv`
  - `build_paper_data_fill_pack.py` -> copies `paper_ready_recovery_table.csv` when a unified recovery export exists
- Still sidecar:
  - `benchmarks/scripts/run_network_report_quant.py` still exists and still writes legacy `benchmarks/runs/network_report_quant/paper_ready_network_report_table.csv`
  - `build_paper_data_fill_pack.py` still retains a fallback to that sidecar file for backward compatibility

## Audit Answers

1. Which exports still read `run_network_report_quant.py` output

- No primary export path now requires it.
- Only the fallback branch in `build_paper_data_fill_pack.py` still reads `benchmarks/runs/network_report_quant/paper_ready_network_report_table.csv` if no unified network-report paper table is present.

2. Whether recovery still lacks aggregate / paper export path

- Aggregate path: no. `run_batch.py` already writes unified `aggregate_metrics.json`.
- Paper export path: no longer missing at the smoke level. `summarize_run.py` now emits `paper_ready_recovery_table.csv`, and the fill-pack builder copies it when present.

3. Whether unified `run_batch` output has enough fields for export

- Yes for bounded aggregate/export:
  - `aggregate_metrics.json` provides run-level counts and task-family summary statistics.
  - `scores/*.json` provides the recovery/network_report subscores needed for family-specific paper tables.
  - `case_index.csv` provides failure visibility and run completeness context.
- No if the requirement is a full paper main-table comparator by itself:
  - unified aggregate does not encode paired baseline-vs-neuroagent comparison rows
  - unified aggregate does not by itself preserve the older sidecar-specific proxy metrics unless derived from scorer outputs

4. Missing field / file contracts that still block paper-table use

- `network_report` unified table is now sourced from scorer outputs, not the old sidecar HTML/proxy pipeline. That is enough for a unified export path, but it changes the metric provenance relative to `run_network_report_quant.py`.
- `recovery` has no manuscript placeholder or existing paper-table consumer in the current paper pack; the export exists, but the paper table contract is not yet defined.
- Smoke runs currently cover bounded baseline smoke only; they are not a substitute for a formal final paper comparison run.
- Method naming is still heterogeneous (`fixed_network_baseline`, `fixed_recovery_baseline`, `human_typical_baseline`), which is acceptable for export generation but weak for manuscript-facing normalization.

## Paper Status

- Can already read unified path:
  - bounded `network_report` paper table export
  - bounded `recovery` paper table export
  - fill-pack network/recovery hooks
- Still sidecar or fallback:
  - legacy `run_network_report_quant.py`
  - fill-pack fallback to `network_report_quant`
- Still not ready for the paper main table:
  - recovery has no defined manuscript table slot
  - unified smoke exports are single-run bounded summaries, not final comparator tables
  - no normalized cross-method export contract yet for network/recovery paper comparisons

## Minimum Remaining Work For Main Paper Tables

- Define the manuscript-facing table schema for `recovery`.
- Normalize method labels for manuscript export.
- Run the same unified export path on the intended non-smoke comparison runs.
- Remove the `network_report_quant` fallback once unified exports are guaranteed present in the target run set.
