# Main-Run Enablement Delta

## Unified Path Changes
- run_batch.py now accepts `network_report` and `recovery` (baseline-only path).
- score_case.py now supports `network_report` and `recovery` scoring contracts.
- contracts.md includes MVP gold schemas for both families.

## Main Path vs Sidecar
- Entered main path: baseline runner + score_case + run_batch for both families.
- Still sidecar: run_network_report_quant.py remains a parallel quant script; no recovery quant script exists.

## Exports
- Aggregate metrics from run_batch now include network_report/recovery in run_dir aggregate output.
- Paper export: build_paper_data_fill_pack.py still uses network_report_quant for paper tables; recovery has no paper export hook.

## Next Gaps
- Add gold generation path for recovery/network_report or formalize gold sourcing.
- Add non-baseline runners (neuroagent or full recovery behavior).
- Extend paper export to consume main-run outputs for network_report and recovery.
