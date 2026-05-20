# Snapshot V5 Ingestion Plan

- This pack is ingestion-prep only. It does not modify canonical current or any canonical manifest.
- Pilot manifest reviewed: `/home/zbr/neuro_agent/benchmarks/manifests/pilot_merged_manifest_v1.csv`
- Pilot closed loop status: baseline=True, neuroagent=True, scorer=True, export=True
- Ingestion-ready candidates: 104
- Rejections / holds: 8

## Ready By Lane
- annotation: 38
- case_control / group_comparison: 29
- lateralization: 33
- meta_derived: 4

## Main Hold Reasons
- high_duplicate_pressure: 7
- independence_not_stable; high_duplicate_pressure: 1

## Recommendation
- Use this pack for v5 candidate-manifest review and canonical update planning, not for direct canonical insertion.
- Prioritize lanes with strong provenance, low duplicate pressure, and stable pilot coverage first.
