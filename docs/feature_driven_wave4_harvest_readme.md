# Feature-Driven Wave4 Harvest

Wave4 uses feature profiles, metadata-first scoring, thresholded resolve, and thresholded download.

## Profile Counts

- case_control_group_comparison: harvest=99 resolve=88 download=4
- meta_derived: harvest=250 resolve=156 download=4
- annotation: harvest=177 resolve=60 download=0
- lateralization: harvest=116 resolve=44 download=0

## Source Coverage Audit

- case_control_group_comparison: continue_neurovault | Explicit patient/control collections are still surfacing in NeuroVault.
- meta_derived: parallel_external_sources | NeuroVault meta hits remain limited or overly figure/decoder/coactivation-heavy.
- annotation: continue_neurovault | Annotation-like static maps remain abundant in NeuroVault.
- lateralization: continue_neurovault | NeuroVault still yields usable left/right or bilateral map carriers.

## Operating Rule

- Metadata search comes first; downloads are only a thresholded side-effect of profile confidence.
- NeuroVault remains the first source, but low-recall lanes are flagged for external parallel sourcing rather than blind re-downloading.
