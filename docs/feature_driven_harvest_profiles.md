# Feature-Driven Harvest Profiles

This configuration defines the retrieval target before any NeuroVault resolve or download step.

## Core Rule

- Search metadata first.
- Score against required positive and negative signals.
- Resolve only candidates that clear profile review thresholds.
- Download only candidates that clear profile download thresholds and survive dedup checks.
- NeuroVault is the first source, but a lane can still be flagged for external-source parallelization when recall remains weak.

## Profiles

### `case_control_group_comparison`

- Priority: highest.
- Positive focus: explicit patient/control, disease/healthy, between-group, group comparison, case-control, and diagnosis-pair cues such as `SAD + HC`, `MDD + HC`, `BD/BPD + HC`.
- Negative focus: within-patient covariates, seed-connectivity bundles, and searchlight/MVPA style derived maps.
- Preferred carriers: collection description, collection group description, image title, contrast definition.
- Goal: true independent group-comparison base candidates rather than `_vs_` filename guesses.

### `meta_derived`

- Priority: second-highest semantic lane.
- Positive focus: `ALE`, `CBMA`, `meta-analysis`, `activation likelihood estimation`, `coordinate-based meta-analysis`, `multi-study`, `Neurosynth`, `NeuroQuery`, `Stouffer`, `BrainMap`.
- Negative focus: single-subject or single-group maps that only happen to contain weak meta-like tokens.
- Preferred carriers: image title, collection title, collection description.
- Goal: keep recall high, but mark the lane for external parallel sources when NeuroVault hits remain sparse or low-confidence.

### `annotation`

- Priority: high because v4 task-family gap is still large.
- Positive focus: lesion/stat-map semantics, anatomical targets, language/semantic content, atlas-like carriers.
- Negative focus: meta-derived or explicit group-comparison semantics.
- Preferred carriers: image title, image description, collection title/description.
- Goal: independent static maps that add region-labeling coverage rather than obvious derived bundles.

### `lateralization`

- Priority: high because v4 task-family gap is still large.
- Positive focus: left/right/bilateral/hemispheric semantics and explicit lateralization labels.
- Negative focus: case-control or meta-derived semantics.
- Preferred carriers: image title and image description.
- Goal: independent left-right or bilateral ambiguity cases, not ordinary clinical group contrasts.

## Threshold Use

- `review_threshold`: candidate is worth resolve/manual queueing.
- `download_threshold`: candidate is strong enough for thresholded sidecar download.
- Thresholds are lane-specific because case-control and meta-derived need stricter semantics than annotation and lateralization.
