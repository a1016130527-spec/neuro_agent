import asyncio
import io
import sys

import pytest
from starlette.datastructures import UploadFile

from tests.conftest import import_fresh, make_module


async def _collect_streaming_body(resp):
    chunks = []
    async for item in resp.body_iterator:
        if isinstance(item, bytes):
            chunks.append(item.decode("utf-8"))
        else:
            chunks.append(item)
    return "".join(chunks)


@pytest.mark.api
def test_analyze_emits_sse_and_done(monkeypatch):
    class FakeToolbox:
        def inspect_data(self, file_path):
            return {"path": file_path, "has_file": bool(file_path)}

    async def _planner_agent(_query, _inspection):
        yield {"type": "planner_chunk", "content": "..."}
        yield {"type": "planner_finish", "plan": {"pipeline": [], "direct_response": "hello"}}

    async def _executer_agent(_plan, _path):
        yield {"type": "executer_finish", "final_results": {"answer": "hello"}}

    monkeypatch.setitem(sys.modules, "app.core.toolbox", make_module("app.core.toolbox", toolbox=FakeToolbox()))
    monkeypatch.setitem(sys.modules, "app.agents.planner", make_module("app.agents.planner", planner_agent=_planner_agent))
    monkeypatch.setitem(sys.modules, "app.agents.executer", make_module("app.agents.executer", executer_agent=_executer_agent))

    routes = import_fresh("app.api.routes")

    fake_upload = UploadFile(filename="x.nii.gz", file=io.BytesIO(b"fake"))
    resp = asyncio.run(routes.analyze_endpoint(query="test", file=fake_upload))
    body = asyncio.run(_collect_streaming_body(resp))

    assert resp.status_code == 200
    assert "data:" in body
    assert "planner_finish" in body
    assert "executer_finish" in body
    assert "[DONE]" in body
