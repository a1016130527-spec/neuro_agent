import asyncio
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException

from tests.conftest import import_fresh, make_module


@pytest.fixture
def routes_mod(monkeypatch):
    class FakeToolbox:
        aal_code_to_label = {4101: "Hippocampus_L", 4102: "Hippocampus_R"}

        def inspect_data(self, file_path):
            return {"path": file_path, "has_file": bool(file_path)}

        def build_aal_roi_mask_img(self, ids, weights=None):
            class _FakeImg:
                pass

            return _FakeImg()

        def _load_gene_names(self, _path):
            return ["GENE1", "GENE2"]

        def _ensure_ref_mni_path(self):
            return "temp_data/ref_mni.nii.gz"

    async def _planner_agent(_query, _inspection):
        yield {"type": "planner_finish", "plan": {"pipeline": [], "direct_response": "ok"}}

    async def _executer_agent(_plan, _path):
        yield {"type": "executer_finish", "final_results": {"answer": "ok"}}

    monkeypatch.setitem(sys.modules, "app.core.toolbox", make_module("app.core.toolbox", toolbox=FakeToolbox()))
    monkeypatch.setitem(sys.modules, "app.agents.planner", make_module("app.agents.planner", planner_agent=_planner_agent))
    monkeypatch.setitem(sys.modules, "app.agents.executer", make_module("app.agents.executer", executer_agent=_executer_agent))

    routes = import_fresh("app.api.routes")
    monkeypatch.setattr(routes.nib, "save", lambda img, path: None)
    return routes


@pytest.mark.api
def test_roi_mask_rejects_non_aal(routes_mod):
    with pytest.raises(HTTPException) as e:
        asyncio.run(routes_mod.roi_mask(atlas="foo", ids="1,2", weights=None))
    assert e.value.status_code == 400


@pytest.mark.api
def test_roi_mask_rejects_bad_ids(routes_mod):
    with pytest.raises(HTTPException) as e:
        asyncio.run(routes_mod.roi_mask(atlas="aal", ids="abc", weights=None))
    assert e.value.status_code == 400


@pytest.mark.api
def test_preview_missing_file_returns_404(routes_mod):
    with pytest.raises(HTTPException) as e:
        asyncio.run(routes_mod.preview_nifti("not-exist.nii.gz"))
    assert e.value.status_code == 404


@pytest.mark.api
def test_report_path_escape_is_rejected(routes_mod):
    with pytest.raises(HTTPException) as e:
        asyncio.run(routes_mod.get_report("../../secret.txt"))
    assert e.value.status_code == 400


@pytest.mark.api
def test_report_not_found(routes_mod):
    with pytest.raises(HTTPException) as e:
        asyncio.run(routes_mod.get_report("missing.html"))
    assert e.value.status_code == 404


@pytest.mark.api
def test_root_endpoint(routes_mod):
    resp = asyncio.run(routes_mod.read_index())
    assert resp.status_code == 200
    assert Path("static/index.html").exists()
