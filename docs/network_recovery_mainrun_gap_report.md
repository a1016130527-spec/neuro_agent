# Network/Recovery Main-Run Gap Report

## network_report

- Current base / derived / eval: 40 / 60 / 100
- Gold ready: no (missing benchmarks/gold/network_report)
- Scorer ready: no (score_case.py does not support network_report; score_network_v2 missing)
- Runner ready: partial (run_network_report_quant exists but is not a main runner)
- Why not in main benchmark: run_batch blocks non-atlas tasks; no gold/scorer schema; network runner not wired to batch entry.
- Minimal viable path: define network gold schema + scorer; add a network-capable runner or batch mode; wire to batch entry; add gold files or gold generation strategy.
- Structural vs engineering gaps: structural = missing scoring contract and gold schema; engineering = batch entry restriction + lack of integrated runner.

## recovery

- Current base / derived / eval: 30 / 70 / 100
- Gold ready: no (missing benchmarks/gold/recovery)
- Scorer ready: no (score_case.py does not support recovery; score_recovery_v2 missing)
- Runner ready: no (no recovery runner found)
- Why not in main benchmark: run_batch blocks non-atlas tasks; no gold/scorer schema; no recovery runner or batch entry integration.
- Minimal viable path: define recovery gold schema + scorer; implement recovery runner; wire to batch entry; stage gold assets or generation pipeline.
- Structural vs engineering gaps: structural = missing scoring contract and gold schema; engineering = missing runner + batch entry restriction.

