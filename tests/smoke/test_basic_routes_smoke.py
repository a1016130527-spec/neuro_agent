import asyncio
import sys

import pytest

from tests.conftest import import_fresh, make_module


@pytest.mark.smoke
def test_info_and_genes_routes_smoke(monkeypatch):
    class FakeToolbox:
        aal_code_to_label = {}

        def _load_gene_names(self, _path):
            return ["A", "B"]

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

    info = asyncio.run(routes.get_sys_info())
    genes = asyncio.run(routes.get_gene_names())

    assert "model_name" in info
    assert genes["genes"] == ["A", "B"]
