# Source Coverage Gap Audit

This audit evaluates whether NeuroVault is enough for each feature-driven lane or whether external-source parallelization should start.

## case_control_group_comparison

- Harvest candidates: 99
- Resolved candidates: 88
- Review-ready candidates: 88
- Download-ready candidates: 52
- Strong independent candidates: 40
- Unique collections: 13
- Recommendation: continue_neurovault
- External priority: medium_high
- Suggested external sources: public clinical cohort stat maps; stroke/tumor group-contrast repositories
- Rationale: Explicit patient/control collections are still surfacing in NeuroVault.

## meta_derived

- Harvest candidates: 250
- Resolved candidates: 156
- Review-ready candidates: 157
- Download-ready candidates: 65
- Strong independent candidates: 62
- Unique collections: 44
- Recommendation: parallel_external_sources
- External priority: high
- Suggested external sources: Neurosynth/NeuroQuery curated exports; BrainMap/ALE repositories; published CBMA supplements
- Rationale: NeuroVault meta hits remain limited or overly figure/decoder/coactivation-heavy.

## annotation

- Harvest candidates: 177
- Resolved candidates: 60
- Review-ready candidates: 65
- Download-ready candidates: 5
- Strong independent candidates: 5
- Unique collections: 35
- Recommendation: continue_neurovault
- External priority: medium
- Suggested external sources: ATLAS lesion cases; atlas/stat-map repositories
- Rationale: Annotation-like static maps remain abundant in NeuroVault.

## lateralization

- Harvest candidates: 116
- Resolved candidates: 44
- Review-ready candidates: 44
- Download-ready candidates: 19
- Strong independent candidates: 19
- Unique collections: 25
- Recommendation: continue_neurovault
- External priority: medium
- Suggested external sources: ATLAS/OASIS lateralized lesion or ROI exports; curated bilateral hard cases
- Rationale: NeuroVault still yields usable left/right or bilateral map carriers.
