from pathlib import Path


def test_region_functional_enrichment_report_has_task_specific_sections() -> None:
    src = Path("app/core/toolbox.py").read_text(encoding="utf-8")

    marker = 'if analysis_type == "region_functional_enrichment":'
    assert marker in src

    branch = src.split(marker, 1)[1].split("        else:", 1)[0]

    assert "Top-K Enriched Terms" in branch
    assert "Field Definitions" in branch
    assert "activated_voxels" in branch
    assert "activation_fraction" in branch
    assert "right-tail hypergeometric" in branch
    assert "Functional Enrichment Strategy" in branch

    assert "Left Hemisphere" not in branch
    assert "Lateralization Index (LI)" not in branch
