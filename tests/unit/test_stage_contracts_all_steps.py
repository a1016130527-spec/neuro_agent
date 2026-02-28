import sys
from copy import deepcopy

import pytest

from tests.conftest import import_fresh, make_module


ALL_STEP_ACTIONS = {
    "inspect_data",
    "preprocess_standardize_space",
    "parcellate_and_extract",
    "calculate_lateralization",
    "generate_report",
    "load_connectivity_matrix",
    "threshold_matrix",
    "compute_graph_metrics",
    "build_static_connectivity_matrix",
    "auto_annotate_static_map",
    "region_functional_enrichment",
    "region_gene_enrichment",
    "fc_functional_enrichment",
    "gene_expression_map",
    "gene_expression_decoding",
    "receptor_gene_colocalization",
    "parcellate_brain",
    "build_connectivity_matrix",
    "aal_find_lr_ids",
    "build_aal_roi_mask_nifti",
}


def _result_for_action(action: str):
    if action in {
        "inspect_data",
        "parcellate_and_extract",
        "calculate_lateralization",
        "load_connectivity_matrix",
        "threshold_matrix",
        "compute_graph_metrics",
        "build_static_connectivity_matrix",
        "region_functional_enrichment",
        "region_gene_enrichment",
        "fc_functional_enrichment",
        "gene_expression_map",
        "gene_expression_decoding",
        "receptor_gene_colocalization",
        "parcellate_brain",
        "build_connectivity_matrix",
    }:
        return {"_primary": True, "action": action, "ok": True}

    if action == "auto_annotate_static_map":
        return {
            "_primary": True,
            "action": action,
            "atlas_used": "aal",
            "top_rois": [{"roi_id": 1, "label": "ROI_1"}],
        }

    if action == "preprocess_standardize_space":
        return "temp_data/preprocessed.nii.gz"

    if action == "generate_report":
        return {"report": "ok"}

    if action == "aal_find_lr_ids":
        return (4101, 4102, "Hippocampus_L", "Hippocampus_R")

    if action == "build_aal_roi_mask_nifti":
        return "temp_data/mask.nii.gz"

    return {"action": action, "ok": True}


class _ContractToolbox:
    def __init__(self):
        self.trace_log = [{"step": "inspect_data", "details": "ok"}]
        self.called = []

    def aal_find_lr_ids(self, roi_name):
        self.called.append(("aal_find_lr_ids", {"roi_name": roi_name}))
        return 4101, 4102, "Hippocampus_L", "Hippocampus_R"

    def build_aal_roi_mask_nifti(self, roi_ids, output_path):
        self.called.append(("build_aal_roi_mask_nifti", {"roi_ids": roi_ids, "output_path": output_path}))
        return output_path

    def __getattr__(self, action):
        if action not in ALL_STEP_ACTIONS:
            raise AttributeError(action)

        def _f(**kwargs):
            self.called.append((action, deepcopy(kwargs)))

            cb = kwargs.get("_progress_cb")
            if action == "preprocess_standardize_space" and cb:
                cb({"stage": "Rigid", "level": 0, "overall_progress": 20})
                cb({"stage": "Affine", "level": 0, "overall_progress": 80})
                cb({"stage": "SyN", "level": 0, "overall_progress": 100})

            return _result_for_action(action)

        return _f


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("action", sorted(ALL_STEP_ACTIONS - {"aal_find_lr_ids", "build_aal_roi_mask_nifti"}))
async def test_stage_contract_for_each_action(monkeypatch, action):
    tb = _ContractToolbox()
    fake_toolbox_mod = make_module("app.core.toolbox", toolbox=tb)

    def _eval(trace):
        return [{"target_step": "inspect_data", "message": "ok"}] if trace else []

    fake_eval_mod = make_module("app.agents.evaluator", evaluator_agent=_eval)

    monkeypatch.setitem(sys.modules, "app.core.toolbox", fake_toolbox_mod)
    monkeypatch.setitem(sys.modules, "app.agents.evaluator", fake_eval_mod)

    executer = import_fresh("app.agents.executer")
    monkeypatch.setattr(executer, "resolve_step_args", lambda x: x)
    async def _fake_to_thread(func, **kwargs):
        return func(**kwargs)
    monkeypatch.setattr(executer.asyncio, "to_thread", _fake_to_thread)

    params = {}
    if action == "calculate_lateralization":
        params = {"roi_name": "Hippocampus"}
    elif action in {"threshold_matrix", "compute_graph_metrics", "build_static_connectivity_matrix"}:
        params = {"matrix": [[0, 1], [1, 0]]}
    elif action in {"gene_expression_map", "receptor_gene_colocalization"}:
        params = {"source_file": "uploaded_image", "gene_names": "A B"}

    plan = {
        "pipeline": [
            {
                "step": 1,
                "action": action,
                "parameters": params,
                "output_var": f"out_{action}",
            }
        ]
    }

    events = []
    async for event in executer.executer_agent(plan, "temp_data/input.nii.gz"):
        events.append(event)

    assert any(e.get("type") == "executer_log" for e in events)
    assert any(e.get("type") == "executer_finish" for e in events)

    finish = [e for e in events if e.get("type") == "executer_finish"][-1]
    final_results = finish.get("final_results", {})
    assert f"out_{action}" in final_results

    if action == "preprocess_standardize_space":
        assert any(e.get("type") == "ants_progress" for e in events)
        assert any(e.get("type") == "mni_update" for e in events)

    if action in {"calculate_lateralization", "auto_annotate_static_map"}:
        assert any(e.get("type") == "roi_update" for e in events)

    if action == "generate_report":
        called = [item for item in tb.called if item[0] == "generate_report"]
        assert called
        _, kwargs = called[-1]
        assert "_context" in kwargs
        assert "_trace_log" in kwargs
        assert "_run_start_ts" in kwargs


@pytest.mark.unit
@pytest.mark.asyncio
async def test_stage_contract_completeness_against_public_toolbox(monkeypatch):
    import ast
    from pathlib import Path

    src = Path("app/core/toolbox.py").read_text(encoding="utf-8")
    mod = ast.parse(src)

    public_methods = set()
    for node in mod.body:
        if isinstance(node, ast.ClassDef) and node.name == "NeuroToolbox":
            for fn in node.body:
                if isinstance(fn, ast.FunctionDef) and not fn.name.startswith("_"):
                    public_methods.add(fn.name)

    assert public_methods <= ALL_STEP_ACTIONS


@pytest.mark.unit
@pytest.mark.asyncio
async def test_stage_contract_pipeline_data_linking(monkeypatch):
    tb = _ContractToolbox()
    fake_toolbox_mod = make_module("app.core.toolbox", toolbox=tb)
    fake_eval_mod = make_module("app.agents.evaluator", evaluator_agent=lambda trace: [])

    monkeypatch.setitem(sys.modules, "app.core.toolbox", fake_toolbox_mod)
    monkeypatch.setitem(sys.modules, "app.agents.evaluator", fake_eval_mod)

    executer = import_fresh("app.agents.executer")
    monkeypatch.setattr(executer, "resolve_step_args", lambda x: x)
    async def _fake_to_thread(func, **kwargs):
        return func(**kwargs)
    monkeypatch.setattr(executer.asyncio, "to_thread", _fake_to_thread)

    plan = {
        "pipeline": [
            {
                "step": 1,
                "action": "parcellate_and_extract",
                "parameters": {"source_file": "uploaded_image"},
                "output_var": "roi_data",
            },
            {
                "step": 2,
                "action": "calculate_lateralization",
                "parameters": {"source_file": "roi_data", "roi_name": "Hippocampus"},
                "output_var": "li",
            },
            {
                "step": 3,
                "action": "generate_report",
                "parameters": {"data": "li"},
                "output_var": "report",
            },
        ]
    }

    events = []
    async for event in executer.executer_agent(plan, "temp_data/input.nii.gz"):
        events.append(event)

    finish = [e for e in events if e.get("type") == "executer_finish"][-1]
    context = finish.get("final_results", {})

    assert "roi_data" in context
    assert "li" in context
    assert "report" in context

    calc_calls = [x for x in tb.called if x[0] == "calculate_lateralization"]
    assert calc_calls
    assert calc_calls[-1][1]["source_file"] == context["roi_data"]
