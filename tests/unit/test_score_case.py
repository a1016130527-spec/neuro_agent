from __future__ import annotations

import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import score_case as scorer


def _base_pred(case_id: str, task_family: str, task_result: dict) -> dict:
    return {
        "case_id": case_id,
        "task_family": task_family,
        "method": "unit_test",
        "status": "success",
        "task_result": task_result,
    }


def _base_gold(case_id: str, task_family: str, gold_result: dict) -> dict:
    return {
        "case_id": case_id,
        "task_family": task_family,
        "status": "success",
        "gold_result": gold_result,
    }


def test_high_score_lateralization_case_is_ok() -> None:
    pred = _base_pred(
        "LI_OK_001",
        "lateralization",
        {
            "matched_pair": {
                "family": "7Networks DorsAttn PrCv",
                "left": "7Networks LH DorsAttn PrCv 1",
                "right": "7Networks RH DorsAttn PrCv 1",
            },
            "left_value": 1.1,
            "right_value": 1.0,
            "classification": "bilateral",
            "lateralization_index": 0.04,
            "requested_atlas": "schaefer",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
        },
    )
    gold = _base_gold(
        "LI_OK_001",
        "lateralization",
        {
            "requested_atlas": "schaefer",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "accepted_hemisphere_parse": ["left", "right"],
            "accepted_bilateral_pairs": [
                {
                    "family": "7Networks DorsAttn PrCv",
                    "left": "7Networks LH DorsAttn PrCv 1",
                    "right": "7Networks RH DorsAttn PrCv 1",
                }
            ],
            "accepted_classifications": ["bilateral"],
            "li_tolerance": 0.05,
            "reference_evidence": {
                "reference_a_path": "/tmp/ref_a.json",
                "reference_b_path": "/tmp/ref_b.json",
                "reference_a_li": 0.04,
                "reference_b_li": 0.04,
                "reference_a_classification": "bilateral",
                "reference_b_classification": "bilateral",
            },
        },
    )

    result = scorer.score_prediction_against_gold(pred, gold)

    assert result["score_status"] == "ok"
    assert result["primary_score"] > 0.99
    assert result["subscores"]["decision_score"] == 1.0


def test_prediction_schema_missing_core_fields() -> None:
    pred = {
        "case_id": "ROI_BAD_PRED",
        "task_family": "roi_quant",
        "task_result": {
            "requested_atlas": "schaefer",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
        },
    }
    gold = _base_gold(
        "ROI_BAD_PRED",
        "roi_quant",
        {
            "requested_atlas": "schaefer",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "accepted_roi_regions": ["a"],
            "reference_evidence": {
                "reference_a_top": ["a"],
                "reference_b_top": ["a"],
                "reference_a_path": "/tmp/ref_a.json",
                "reference_b_path": "/tmp/ref_b.json",
            },
        },
    )

    result = scorer.score_prediction_against_gold(pred, gold)

    assert result["score_status"] == "invalid_prediction_schema"
    assert result["primary_score"] == 0.0


def test_neuroagent_roi_quant_rejects_compute_roi_stats_payload() -> None:
    vector = [
        {
            "rank": 1,
            "roi_key": "roi_id=1|canonical=roi_a|hemisphere=midline_or_unknown|roi_name=roi_a",
            "roi_id": 1,
            "roi_name": "roi_a",
            "canonical_label": "roi_a",
            "region_family": "roi_a",
            "hemisphere": "midline_or_unknown",
            "mean": 1.0,
            "mean_abs": 1.0,
        }
    ]
    pred = _base_pred(
        "ROI_CONTAMINATED",
        "roi_quant",
        {
            "atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "roi_rows": vector,
            "full_roi_rows": vector,
            "summary": {"n_ranked_rois": 1},
            "top_k": 1,
            "requested_atlas": "schaefer",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "roi_backend": "compute_roi_stats",
            "roi_backend_audit": {
                "roi_backend_selected": "compute_roi_stats",
                "ranked_rows_source": "compute_roi_stats",
                "full_domain_source": "compute_roi_stats_stable_atlas_order",
            },
            "roi_agent_metadata": {
                "scoring_source": "compute_roi_stats",
                "atlas_choice": {"requested_atlas": "schaefer", "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm"},
                "parcellation": {"extractor": "compute_roi_stats"},
            },
        },
    )
    pred["method"] = "neuroagent"
    gold = _base_gold(
        "ROI_CONTAMINATED",
        "roi_quant",
        {
            "requested_atlas": "schaefer",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "accepted_roi_regions": ["roi_a"],
            "accepted_roi_vector": vector,
            "full_roi_vector": vector,
            "reference_evidence": {
                "reference_a_top": ["roi_a"],
                "reference_b_top": ["roi_a"],
                "reference_a_path": "/tmp/ref_a.json",
                "reference_b_path": "/tmp/ref_b.json",
                "consensus_full_roi_vector": vector,
                "reference_thresholds": {"reference_a_value": 0.0, "reference_b_value": 0.0},
            },
        },
    )

    result = scorer.score_prediction_against_gold(pred, gold)

    assert result["score_status"] == "contaminated_prediction_payload"
    assert result["primary_score"] == 0.0
    assert "compute_roi_stats" in result["error_flags"][0]


def test_neuroagent_roi_quant_accepts_raw_roi_table_payload() -> None:
    vector = [
        {
            "rank": 1,
            "roi_key": "roi_id=1|canonical=roi_a|hemisphere=midline_or_unknown|roi_name=roi_a",
            "roi_id": 1,
            "roi_name": "roi_a",
            "canonical_label": "roi_a",
            "region_family": "roi_a",
            "hemisphere": "midline_or_unknown",
            "mean": 1.0,
            "mean_abs": 1.0,
        },
        {
            "rank": 2,
            "roi_key": "roi_id=2|canonical=roi_b|hemisphere=midline_or_unknown|roi_name=roi_b",
            "roi_id": 2,
            "roi_name": "roi_b",
            "canonical_label": "roi_b",
            "region_family": "roi_b",
            "hemisphere": "midline_or_unknown",
            "mean": 0.5,
            "mean_abs": 0.5,
        },
    ]
    pred = _base_pred(
        "ROI_RAW_OK",
        "roi_quant",
        {
            "atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "roi_rows": vector,
            "full_roi_rows": vector,
            "summary": {"n_ranked_rois": 2},
            "top_k": 2,
            "requested_atlas": "schaefer",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "roi_backend": "raw_result",
            "roi_backend_audit": {
                "roi_backend_selected": "raw_result",
                "ranked_rows_source": "raw_result.roi_table",
                "full_domain_source": "raw_result.roi_table_stable_atlas_order",
            },
            "roi_agent_metadata": {
                "scoring_source": "raw_result_roi_table",
                "atlas_choice": {"requested_atlas": "schaefer", "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm"},
                "parcellation": {"extractor": "raw_result.roi_table"},
            },
        },
    )
    pred["method"] = "neuroagent"
    gold = _base_gold(
        "ROI_RAW_OK",
        "roi_quant",
        {
            "requested_atlas": "schaefer",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "accepted_roi_regions": ["roi_a", "roi_b"],
            "accepted_roi_vector": vector,
            "full_roi_vector": vector,
            "reference_evidence": {
                "reference_a_top": ["roi_a", "roi_b"],
                "reference_b_top": ["roi_a", "roi_b"],
                "reference_a_path": "/tmp/ref_a.json",
                "reference_b_path": "/tmp/ref_b.json",
                "consensus_full_roi_vector": vector,
                "reference_thresholds": {"reference_a_value": 0.0, "reference_b_value": 0.0},
            },
        },
    )

    result = scorer.score_prediction_against_gold(pred, gold)

    assert result["score_status"] == "ok"
    assert result["primary_score"] == 1.0


def test_gold_missing_reference_fields_returns_missing_reference_data() -> None:
    pred = _base_pred(
        "LI_BAD_GOLD",
        "lateralization",
        {
            "matched_pair": {"family": "fam", "left": "left a", "right": "right a"},
            "left_value": 1.0,
            "right_value": 1.0,
            "classification": "bilateral",
            "lateralization_index": 0.0,
            "requested_atlas": "schaefer",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
        },
    )
    gold = _base_gold(
        "LI_BAD_GOLD",
        "lateralization",
        {
            "requested_atlas": "schaefer",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "accepted_hemisphere_parse": ["left", "right"],
            "accepted_bilateral_pairs": [{"family": "fam", "left": "left a", "right": "right a"}],
            "accepted_classifications": ["bilateral"],
            "li_tolerance": 0.05,
            "reference_evidence": {
                "reference_a_path": "/tmp/ref_a.json",
                "reference_b_path": "/tmp/ref_b.json",
                "reference_a_classification": "bilateral",
                "reference_b_classification": "bilateral",
            },
        },
    )

    result = scorer.score_prediction_against_gold(pred, gold)

    assert result["score_status"] == "missing_reference_data"
    assert result["primary_score"] == 0.0


def test_task_family_mismatch_returns_explicit_status() -> None:
    pred = _base_pred(
        "CASE_MISMATCH",
        "roi_quant",
        {
            "roi_rows": [{"roi_name": "A"}],
            "requested_atlas": "schaefer",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
        },
    )
    gold = _base_gold("CASE_MISMATCH", "annotation", {"accepted_label_aliases": ["A"], "consensus_roi_regions": ["A"], "accepted_hemisphere_parse": ["left"], "reference_evidence": {"reference_a_top": ["A"], "reference_b_top": ["A"], "reference_a_path": "/tmp/ref_a.json", "reference_b_path": "/tmp/ref_b.json"}})

    result = scorer.score_prediction_against_gold(pred, gold)

    assert result["score_status"] == "task_family_mismatch"


def test_roi_quant_long_overprediction_is_penalized() -> None:
    consensus_vector = [
        {
            "rank": 1,
            "roi_key": "roi_id=1|canonical=roi_a|hemisphere=midline_or_unknown|roi_name=roi_a",
            "roi_id": 1,
            "roi_name": "roi_a",
            "canonical_label": "roi_a",
            "region_family": "roi_a",
            "hemisphere": "midline_or_unknown",
            "mean": 1.0,
            "mean_abs": 1.0,
            "max_abs": 1.0,
            "voxel_count": 10,
            "active_voxel_fraction": 1.0,
        },
        {
            "rank": 2,
            "roi_key": "roi_id=2|canonical=roi_b|hemisphere=midline_or_unknown|roi_name=roi_b",
            "roi_id": 2,
            "roi_name": "roi_b",
            "canonical_label": "roi_b",
            "region_family": "roi_b",
            "hemisphere": "midline_or_unknown",
            "mean": 0.8,
            "mean_abs": 0.8,
            "max_abs": 0.8,
            "voxel_count": 8,
            "active_voxel_fraction": 1.0,
        },
        {
            "rank": 3,
            "roi_key": "roi_id=3|canonical=roi_c|hemisphere=midline_or_unknown|roi_name=roi_c",
            "roi_id": 3,
            "roi_name": "roi_c",
            "canonical_label": "roi_c",
            "region_family": "roi_c",
            "hemisphere": "midline_or_unknown",
            "mean": 0.6,
            "mean_abs": 0.6,
            "max_abs": 0.6,
            "voxel_count": 6,
            "active_voxel_fraction": 1.0,
        },
    ]
    gold = _base_gold(
        "ROI_OVERPREDICT",
        "roi_quant",
        {
            "requested_atlas": "schaefer",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "accepted_roi_regions": ["roi_a", "roi_b", "roi_c"],
            "accepted_roi_vector": consensus_vector,
            "full_roi_vector": consensus_vector,
            "consensus_roi_regions": ["roi_a", "roi_b"],
            "roi_rank_tolerance": 1,
            "reference_evidence": {
                "reference_a_top": ["roi_a", "roi_b"],
                "reference_b_top": ["roi_a", "roi_b"],
                "reference_a_path": "/tmp/ref_a.json",
                "reference_b_path": "/tmp/ref_b.json",
                "consensus_full_roi_vector": consensus_vector,
                "reference_thresholds": {"reference_a_value": 0.0, "reference_b_value": 0.0},
            },
        },
    )
    short_pred = _base_pred(
        "ROI_OVERPREDICT",
        "roi_quant",
        {
            "atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "roi_rows": [{"roi_name": "roi_a"}, {"roi_name": "roi_b"}],
            "full_roi_rows": consensus_vector[:2],
            "summary": "short",
            "top_k": 2,
            "requested_atlas": "schaefer",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "roi_agent_metadata": {"atlas_choice": {"requested_atlas": "schaefer", "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm"}},
        },
    )
    long_pred = _base_pred(
        "ROI_OVERPREDICT",
        "roi_quant",
        {
            "atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "roi_rows": [
                {"roi_name": "roi_a"},
                {"roi_name": "roi_b"},
                {"roi_name": "roi_x"},
                {"roi_name": "roi_y"},
                {"roi_name": "roi_z"},
            ],
            "full_roi_rows": consensus_vector
            + [
                {
                    "rank": 4,
                    "roi_key": "roi_id=4|canonical=roi_x|hemisphere=midline_or_unknown|roi_name=roi_x",
                    "roi_id": 4,
                    "roi_name": "roi_x",
                    "canonical_label": "roi_x",
                    "region_family": "roi_x",
                    "hemisphere": "midline_or_unknown",
                    "mean": 0.4,
                    "mean_abs": 0.4,
                    "max_abs": 0.4,
                    "voxel_count": 4,
                    "active_voxel_fraction": 1.0,
                },
                {
                    "rank": 5,
                    "roi_key": "roi_id=5|canonical=roi_y|hemisphere=midline_or_unknown|roi_name=roi_y",
                    "roi_id": 5,
                    "roi_name": "roi_y",
                    "canonical_label": "roi_y",
                    "region_family": "roi_y",
                    "hemisphere": "midline_or_unknown",
                    "mean": 0.3,
                    "mean_abs": 0.3,
                    "max_abs": 0.3,
                    "voxel_count": 3,
                    "active_voxel_fraction": 1.0,
                },
                {
                    "rank": 6,
                    "roi_key": "roi_id=6|canonical=roi_z|hemisphere=midline_or_unknown|roi_name=roi_z",
                    "roi_id": 6,
                    "roi_name": "roi_z",
                    "canonical_label": "roi_z",
                    "region_family": "roi_z",
                    "hemisphere": "midline_or_unknown",
                    "mean": 0.2,
                    "mean_abs": 0.2,
                    "max_abs": 0.2,
                    "voxel_count": 2,
                    "active_voxel_fraction": 1.0,
                },
            ],
            "summary": "long",
            "top_k": 5,
            "requested_atlas": "schaefer",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "roi_agent_metadata": {"atlas_choice": {"requested_atlas": "schaefer", "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm"}},
        },
    )

    short_result = scorer.score_prediction_against_gold(short_pred, gold)
    long_result = scorer.score_prediction_against_gold(long_pred, gold)

    assert short_result["subscores"]["set_match_score"] > long_result["subscores"]["set_match_score"]
    assert any(item["type"] == "overprediction_precision_penalty" for item in long_result["scoring_trace"]["applied_penalties"])


def test_lateralization_reference_disagreement_trace_is_explicit() -> None:
    pred = _base_pred(
        "LI_REF_SPLIT",
        "lateralization",
        {
            "matched_pair": {"family": "fam", "left": "left a", "right": "right a"},
            "left_value": 1.2,
            "right_value": 1.0,
            "classification": "bilateral",
            "lateralization_index": 0.12,
            "requested_atlas": "schaefer",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
        },
    )
    gold = _base_gold(
        "LI_REF_SPLIT",
        "lateralization",
        {
            "requested_atlas": "schaefer",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "accepted_hemisphere_parse": ["left", "right"],
            "accepted_bilateral_pairs": [{"family": "fam", "left": "left a", "right": "right a"}],
            "accepted_classifications": ["bilateral"],
            "li_tolerance": 0.08,
            "reference_evidence": {
                "reference_a_path": "/tmp/ref_a.json",
                "reference_b_path": "/tmp/ref_b.json",
                "reference_a_li": 0.1,
                "reference_b_li": 0.5,
                "reference_a_classification": "bilateral",
                "reference_b_classification": "left_lateralized",
            },
        },
    )

    result = scorer.score_prediction_against_gold(pred, gold)

    assert result["scoring_trace"]["selected_reference"]["reference_id"] == "reference_a"
    assert result["scoring_trace"]["reference_disagreement"] is True


def test_resolved_atlas_match_but_requested_differs_gets_policy_score() -> None:
    pred = _base_pred(
        "ANN_ATLAS_POLICY",
        "annotation",
        {
            "roi_rows": [{"roi_name": "Region A"}],
            "annotations": [{"normalized_label": "Region A", "hemisphere": "left"}],
            "normalized_label": "Region A",
            "top_label_aliases": ["Region A"],
            "requested_atlas": "aal",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
        },
    )
    gold = _base_gold(
        "ANN_ATLAS_POLICY",
        "annotation",
        {
            "requested_atlas": "schaefer",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "accepted_label_aliases": ["Region A"],
            "consensus_roi_regions": ["Region A"],
            "accepted_hemisphere_parse": ["left"],
            "reference_evidence": {
                "reference_a_top": ["Region A"],
                "reference_b_top": ["Region A"],
                "reference_a_path": "/tmp/ref_a.json",
                "reference_b_path": "/tmp/ref_b.json",
            },
        },
    )

    result = scorer.score_prediction_against_gold(pred, gold)

    assert result["subscores"]["atlas_alignment_score"] == 0.6
    assert result["score_status"] == "partial"


def test_roi_quant_ranked_roi_rows_drive_exact_match_when_full_rows_are_stable_order() -> None:
    gold_ranked = [
        {
            "rank": 1,
            "roi_key": "roi_id=2|canonical=roi_b|hemisphere=midline_or_unknown|roi_name=roi_b",
            "roi_id": 2,
            "roi_name": "roi_b",
            "canonical_label": "roi_b",
            "region_family": "roi_b",
            "hemisphere": "midline_or_unknown",
            "mean_abs": 0.9,
        },
        {
            "rank": 2,
            "roi_key": "roi_id=1|canonical=roi_a|hemisphere=midline_or_unknown|roi_name=roi_a",
            "roi_id": 1,
            "roi_name": "roi_a",
            "canonical_label": "roi_a",
            "region_family": "roi_a",
            "hemisphere": "midline_or_unknown",
            "mean_abs": 0.8,
        },
    ]
    gold_full = [
        {
            "rank": 1,
            "roi_key": "roi_id=1|canonical=roi_a|hemisphere=midline_or_unknown|roi_name=roi_a",
            "roi_id": 1,
            "roi_name": "roi_a",
            "canonical_label": "roi_a",
            "region_family": "roi_a",
            "hemisphere": "midline_or_unknown",
            "mean_abs": 0.8,
        },
        {
            "rank": 2,
            "roi_key": "roi_id=2|canonical=roi_b|hemisphere=midline_or_unknown|roi_name=roi_b",
            "roi_id": 2,
            "roi_name": "roi_b",
            "canonical_label": "roi_b",
            "region_family": "roi_b",
            "hemisphere": "midline_or_unknown",
            "mean_abs": 0.9,
        },
    ]
    pred = _base_pred(
        "ROI_STABLE_FULL_ORDER",
        "roi_quant",
        {
            "atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "roi_rows": gold_ranked,
            "full_roi_rows": gold_full,
            "summary": {"n_ranked_rois": 2},
            "top_k": 2,
            "requested_atlas": "schaefer",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "roi_agent_metadata": {"atlas_choice": {"requested_atlas": "schaefer", "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm"}},
        },
    )
    gold = _base_gold(
        "ROI_STABLE_FULL_ORDER",
        "roi_quant",
        {
            "requested_atlas": "schaefer",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "accepted_roi_regions": ["roi_b", "roi_a"],
            "accepted_roi_vector": gold_ranked,
            "full_roi_vector": gold_full,
            "consensus_roi_regions": ["roi_b", "roi_a"],
            "reference_evidence": {
                "reference_a_top": ["roi_b", "roi_a"],
                "reference_b_top": ["roi_b", "roi_a"],
                "reference_a_path": "/tmp/ref_a.json",
                "reference_b_path": "/tmp/ref_b.json",
                "consensus_full_roi_vector": gold_full,
                "reference_thresholds": {"reference_a_value": 0.0, "reference_b_value": 0.0},
            },
        },
    )

    result = scorer.score_prediction_against_gold(pred, gold)

    assert result["subscores"]["region_identity_score"] == 1.0
    assert result["scoring_trace"]["normalization_details"]["pred_ranked_source"] == "roi_rows"
    assert result["scoring_trace"]["normalization_details"]["gold_ranked_source"] == "accepted_roi_vector"


def test_roi_quant_ranked_fallback_is_explicit_when_roi_rows_missing() -> None:
    stable_full = [
        {
            "rank": 1,
            "roi_key": "roi_id=1|canonical=roi_a|hemisphere=midline_or_unknown|roi_name=roi_a",
            "roi_id": 1,
            "roi_name": "roi_a",
            "canonical_label": "roi_a",
            "region_family": "roi_a",
            "hemisphere": "midline_or_unknown",
            "mean_abs": 1.0,
        }
    ]
    pred = _base_pred(
        "ROI_FALLBACK",
        "roi_quant",
        {
            "atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "full_roi_rows": stable_full,
            "summary": {"n_ranked_rois": 1},
            "top_k": 1,
            "requested_atlas": "schaefer",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "roi_agent_metadata": {"atlas_choice": {"requested_atlas": "schaefer", "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm"}},
        },
    )
    gold = _base_gold(
        "ROI_FALLBACK",
        "roi_quant",
        {
            "requested_atlas": "schaefer",
            "resolved_atlas": "Schaefer2018_100Parcels_7Networks_2mm",
            "accepted_roi_regions": ["roi_a"],
            "accepted_roi_vector": stable_full,
            "full_roi_vector": stable_full,
            "consensus_roi_regions": ["roi_a"],
            "reference_evidence": {
                "reference_a_top": ["roi_a"],
                "reference_b_top": ["roi_a"],
                "reference_a_path": "/tmp/ref_a.json",
                "reference_b_path": "/tmp/ref_b.json",
                "consensus_full_roi_vector": stable_full,
                "reference_thresholds": {"reference_a_value": 0.0, "reference_b_value": 0.0},
            },
        },
    )

    result = scorer.score_prediction_against_gold(pred, gold)

    assert result["subscores"]["region_identity_score"] == 1.0
    assert result["scoring_trace"]["normalization_details"]["pred_ranked_source"] == "full_roi_rows_fallback"


def test_network_report_primary_uses_layer_weights() -> None:
    pred = _base_pred(
        "NET_SCORE",
        "network_report",
        {
            "report_sections": ["methods", "results"],
            "graph_metrics": {"clustering_coefficient": 0.1},
            "provenance": {"input_path": "/tmp/input.nii.gz", "input_sha256": "abc", "runtime_seconds": 0.1},
        },
    )
    gold = _base_gold(
        "NET_SCORE",
        "network_report",
        {
            "expected_report_sections": ["methods", "results", "quality checks", "provenance"],
            "expected_graph_metrics": ["clustering_coefficient", "characteristic_path_length"],
            "required_provenance_fields": ["input_path", "input_sha256", "runtime_seconds"],
        },
    )

    result = scorer.score_prediction_against_gold(pred, gold)

    assert result["subscores"]["semantic_score"] == 0.5
    assert result["subscores"]["structure_score"] == 1.0
    assert result["subscores"]["compliance_score"] == 1.0
    assert result["primary_score"] == 0.833333


def test_recovery_primary_uses_layer_weights() -> None:
    pred = _base_pred(
        "REC_SCORE",
        "recovery",
        {
            "status": "warning",
            "warning_expected": True,
            "behavior": "should_warn_or_fail_cleanly",
            "provenance": {"input_path": "/tmp/input.nii.gz", "input_sha256": "abc", "runtime_seconds": 0.1},
        },
    )
    gold = _base_gold(
        "REC_SCORE",
        "recovery",
        {
            "expected_behavior": "should_warn_or_fail_cleanly",
            "expected_warning": True,
            "expected_status": "warning",
            "required_provenance_fields": ["input_path", "input_sha256", "runtime_seconds"],
        },
    )

    result = scorer.score_prediction_against_gold(pred, gold)

    assert result["subscores"]["semantic_score"] == 1.0
    assert result["subscores"]["structure_score"] == 1.0
    assert result["subscores"]["compliance_score"] == 1.0
    assert result["primary_score"] == 1.0
