# External Meta-Derived Profiles v2

Wave2 switches from broad probing to `OSF-first with selective fallback`.

## Core Shift

- `OSF` is now the primary external source.
- `Zenodo` and `Figshare` remain enabled only as lower-weight fallback sources.
- The main objective is to raise recall for real downloadable map assets such as `.nii`, `.nii.gz`, `SDM`/`GingerALE` outputs, and archives that clearly contain maps or coordinates.
- Figure-only, screenshot-only, and record-only objects are still kept as candidates when useful, but they should not dominate the download batch.

## Positive Signals

- `ALE`
- `activation likelihood estimation`
- `CBMA`
- `coordinate-based meta-analysis`
- `meta-analysis`
- `SDM`
- `SDM-PSI`
- `GingerALE`
- `coordinates`
- `NIfTI`
- `nii`
- `statistical map`
- downloadable archive with maps or coordinates
- `multi-study`
- `pooled activation`

## Negative Signals

- `figure only`
- `screenshot`
- `decoder only`
- `coactivation figure`
- `review article without asset`
- `record-only with no file`
- `PDF-only with no downloadable map package`

## Source Threshold Strategy

- `OSF`: lower review/download thresholds because it currently exposes the best real file trees for meta-analytic maps and archives.
- `GitHub` / `publisher supplementary`: medium priority, only worth download when file-level map assets are explicit.
- `Zenodo` / `Figshare`: lower source priority and higher download thresholds; record-only hits should usually stay candidate-only.

## OSF Focus

Wave2 prioritizes:

- direct `.nii` / `.nii.gz`
- `SDM` result bundles
- `GingerALE` output folders
- `ALE results` folders
- archives explicitly tied to maps or coordinates

This is an `OSF-first with selective fallback` configuration, not a broad external crawl.
