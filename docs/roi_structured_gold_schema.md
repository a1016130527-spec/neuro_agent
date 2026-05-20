# ROI Structured Gold Schema

This schema is for the ROI-only structured benchmark track.

## Required Fields

- `case_id`: benchmark case id.
- `atlas_name`: atlas label/name used for ROI universe.
- `atlas_version`: atlas version if known, otherwise `unknown`.
- `space`: spatial grid/space used for candidate generation.
- `value_definition`: fixed to `positive_signal_mass_fraction`.
- `roi_universe`: ordered ROI descriptors for scoring.
- `roi_values`: mapping from canonical ROI key to positive signal mass fraction.
- `accepted_regions_candidate`: automatically selected candidate accepted regions.
- `ranked_regions_candidate`: automatically ranked regions in descending `roi_value`.
- `accepted_regions_final`: human-reviewed accepted regions, empty when not adjudicated.
- `ranked_regions_final`: human-reviewed ranked regions, empty when not adjudicated.
- `gold_source_type`: e.g. `candidate_from_input_image`.
- `gold_generation_rule`: machine-readable rule metadata.
- `review_status`: one of `candidate_only`, `partially_reviewed`, `adjudicated`.
- `reviewer`: reviewer id/name, empty for candidate-only gold.
- `gold_version`: schema/content version.
- `provenance_note`: compact note describing atlas, resampling, interpolation, and source image.

## Value Definition

For each ROI `r`:

```text
m_r = sum_{v in r} max(x_v, 0)
p_r = m_r / sum_k m_k
```

`roi_values` stores `p_r`.

## Candidate Selection

Candidate accepted regions are generated from `ranked_regions_candidate`:

- Sort ROIs by `p_r` descending.
- Include ROIs with `p_r >= 0.05`.
- Stop once cumulative selected `p_r` reaches `0.85`.
- If no ROI passes `0.05`, keep the candidate list empty and mark the case for review.

## Final Gold Policy

Candidate gold is not final gold. If `review_status = candidate_only`, summary and scorer outputs must explicitly label results as candidate-only evaluation.
