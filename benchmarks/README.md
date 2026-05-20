# Benchmark Directory Layout

This directory is organized by benchmark function.

## Functional Folders

- `data/`: data-facing view of benchmark assets, gold files, and manifests.
- `run/`: executable benchmark runners.
- `scoring/`: scoring entrypoints.
- `gold_generation/`: scripts that generate or stage gold/reference files.
- `preprocessing/`: preprocessing and alignment utilities.
- `reporting/`: summary/report export scripts.
- `runtime/`: shared runtime helpers and backend libraries.

## Compatibility Folder

`scripts/` remains as a compatibility folder for historical commands. It contains small plain Python dispatch wrappers that forward to the moved files in the functional folders.

The data folders were moved directly under `data/`:

- `data/assets/`
- `data/gold/`
- `data/manifests/`

Runtime path resolution maps legacy `benchmarks/assets`, `benchmarks/gold`, and `benchmarks/manifests` references to these new locations when possible.

## Suggested Usage

- Use `data/` when looking for inputs, manifests, atlas files, or gold.
- Use `run/` to execute benchmark methods.
- Use `scoring/` to score predictions.
- Use `reporting/` to summarize completed runs.
- Use `runtime/` for shared backend code.
