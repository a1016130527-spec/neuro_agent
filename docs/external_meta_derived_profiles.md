# External Meta-Derived Profiles

This profile drives external-source acquisition for the `meta_derived` lane.

## Operating Rule

- Search public metadata first.
- Score each record or file-level asset against explicit meta-derived signals.
- Resolve downloadable files only after the record clears review threshold.
- Download only when the asset is both high-confidence and provenance-complete.
- Figure-only or weak-provenance records stay as sidecar candidates without forced download.

## Positive Signals

- `ALE`
- `activation likelihood estimation`
- `CBMA`
- `coordinate-based meta-analysis`
- `meta-analysis`
- `multi-study`
- `pooled`
- `quantitative synthesis`
- `GingerALE`
- `SDM`
- `explicit downloadable NIfTI/stat-map mention`
- `Neurosynth` / `NeuroQuery` only when the result looks like a downloadable map asset rather than a screenshot or figure

## Negative Signals

- `figure only`
- `decoder screenshot`
- `coactivation figure without downloadable map`
- `review article without asset`
- `purely text summary without downloadable data`
- `poster` / `abstract only`
- image-only attachments such as `.jpg` / `.png` without paired map assets

## Source Priorities

1. `OSF`
2. `Zenodo`
3. `Figshare`
4. `GitHub`
5. `publisher_supplement`

Rationale:
- `OSF` often exposes project file trees and supplementary map outputs directly.
- `Zenodo` is useful for candidate discovery and occasionally for downloadable archives, but many hits are PDF-only.
- `Figshare` is kept enabled because some records expose downloadable datasets, even though precision is weak.
- `GitHub` and publisher supplements remain lower-priority fallback paths because automation is weaker or access is inconsistent.

## Thresholds

- `review_threshold`: worth resolve and manual queueing.
- `download_threshold`: worth direct sidecar download when provenance is strong and the asset looks like a real map or map archive.
