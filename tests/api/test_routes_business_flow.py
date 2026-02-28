import asyncio
import io
import sys
from pathlib import Path

import pytest
from fastapi import HTTPException
from starlette.datastructures import UploadFile

from tests.conftest import import_fresh, make_module


class FakeNibImage:
    affine = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

    def get_fdata(self, dtype=None):
        import numpy as np

        return np.ones((3, 3, 3), dtype=np.float32)

    def set_data_dtype(self, _dtype):
        return None


class FakeMaskImage:
    pass


async def _collect_streaming_body(resp):
    chunks = []
    async for item in resp.body_iterator:
        if isinstance(item, bytes):
            chunks.append(item.decode("utf-8"))
        else:
            chunks.append(item)
    return "".join(chunks)


def _build_routes(monkeypatch, tmp_path, planner_mode="direct"):
    atlas_file = tmp_path / "aal_labelmap.nii.gz"
    atlas_file.write_bytes(b"fake")
    mni_file = tmp_path / "mni_template.nii.gz"
    mni_file.write_bytes(b"fake")

    class FakeToolbox:
        aal_code_to_label = {1: "A", 2: "B"}

        def inspect_data(self, file_path):
            return {"path": file_path or "temp_data/in.nii.gz", "has_file": True}

        def build_aal_roi_mask_img(self, ids, weights=None):
            return FakeMaskImage()

        def _load_gene_names(self, _path):
            return ["G1", "G2"]

        def _ensure_ref_mni_path(self):
            return str(mni_file)

    async def _planner_agent(_query, _inspection):
        if planner_mode == "direct":
            yield {"type": "planner_finish", "plan": {"pipeline": [], "direct_response": "ok"}}
        elif planner_mode == "pipeline":
            yield {
                "type": "planner_finish",
                "plan": {
                    "pipeline": [{"step": 1, "action": "x", "parameters": {}}],
                    "direct_response": None,
                },
            }
        elif planner_mode == "empty":
            yield {"type": "planner_finish", "plan": {"pipeline": [], "direct_response": None}}
        else:
            yield {"type": "planner_chunk", "content": "..."}

    async def _executer_agent(_plan, _path):
        yield {"type": "executer_log", "content": "running"}
        yield {"type": "executer_finish", "final_results": {"answer": "done"}}

    monkeypatch.setitem(sys.modules, "app.core.toolbox", make_module("app.core.toolbox", toolbox=FakeToolbox()))
    monkeypatch.setitem(sys.modules, "app.agents.planner", make_module("app.agents.planner", planner_agent=_planner_agent))
    monkeypatch.setitem(sys.modules, "app.agents.executer", make_module("app.agents.executer", executer_agent=_executer_agent))

    routes = import_fresh("app.api.routes")
    monkeypatch.setattr(routes.datasets, "fetch_atlas_aal", lambda: make_module("atlas", maps=str(atlas_file)))
    monkeypatch.setattr(routes.nib, "load", lambda *_args, **_kwargs: FakeNibImage())
    monkeypatch.setattr(routes.nib, "save", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(routes.nib, "Nifti1Image", lambda *args, **kwargs: FakeNibImage())
    return routes, atlas_file, mni_file


@pytest.mark.api
def test_atlas_and_labels_endpoints(monkeypatch, tmp_path):
    routes, atlas_file, _mni = _build_routes(monkeypatch, tmp_path)

    resp_map = asyncio.run(routes.atlas_aal_labelmap())
    resp_labels = asyncio.run(routes.atlas_aal_labels())

    assert resp_map.status_code == 200
    assert Path(resp_map.path).name == atlas_file.name
    assert resp_labels.status_code == 200
    assert resp_labels.body.decode("utf-8") == '{"1":"A","2":"B"}'


@pytest.mark.api
def test_roi_mask_success_and_bad_weights(monkeypatch, tmp_path):
    routes, _atlas, _mni = _build_routes(monkeypatch, tmp_path)

    ok = asyncio.run(routes.roi_mask(atlas="aal", ids="1,2", weights="1,0.5"))
    assert ok.status_code == 200

    with pytest.raises(HTTPException) as e:
        asyncio.run(routes.roi_mask(atlas="aal", ids="1,2", weights="x"))
    assert e.value.status_code == 400


@pytest.mark.api
def test_mni_and_report_endpoints(monkeypatch, tmp_path):
    routes, _atlas, mni = _build_routes(monkeypatch, tmp_path)

    report_dir = Path("temp_data") / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report = report_dir / "t.html"
    report.write_text("<h1>ok</h1>", encoding="utf-8")

    mni_resp = asyncio.run(routes.get_mni_template())
    report_resp = asyncio.run(routes.get_report("t.html"))

    assert mni_resp.status_code == 200
    assert Path(mni_resp.path).name == mni.name
    assert report_resp.status_code == 200

    with pytest.raises(HTTPException) as e:
        asyncio.run(routes.get_report("not_found.html"))
    assert e.value.status_code == 404


@pytest.mark.api
def test_analyze_pipeline_and_empty_paths(monkeypatch, tmp_path):
    routes, _atlas, _mni = _build_routes(monkeypatch, tmp_path, planner_mode="pipeline")
    fake_upload = UploadFile(filename="x.nii.gz", file=io.BytesIO(b"fake"))
    resp = asyncio.run(routes.analyze_endpoint(query="q", file=fake_upload))
    body = asyncio.run(_collect_streaming_body(resp))

    assert resp.status_code == 200
    assert "executer_log" in body
    assert "[DONE]" in body

    routes2, _a2, _m2 = _build_routes(monkeypatch, tmp_path, planner_mode="empty")
    resp2 = asyncio.run(routes2.analyze_endpoint(query="q", file=None))
    body2 = asyncio.run(_collect_streaming_body(resp2))
    assert resp2.status_code == 200
    assert "No pipeline generated" in body2


@pytest.mark.api
def test_index_and_genes(monkeypatch, tmp_path):
    routes, _atlas, _mni = _build_routes(monkeypatch, tmp_path)

    genes = asyncio.run(routes.get_gene_names())
    root = asyncio.run(routes.read_index())

    assert genes == {"genes": ["G1", "G2"]}
    assert root.status_code == 200
