import asyncio
import json
import sys
from pathlib import Path

import pytest

from tests.conftest import import_fresh, make_module


class Img3D:
    affine = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

    def get_fdata(self, dtype=None):
        import numpy as np

        return np.ones((3, 3, 3), dtype=np.float32)


class Img2D:
    affine = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]

    def get_fdata(self, dtype=None):
        import numpy as np

        return np.ones((3, 3), dtype=np.float32)


class FakeOut:
    shape = (3, 3, 3)
    affine = type("A", (), {"shape": (4, 4)})()
    header = True

    def get_fdata(self):
        return [1]

    def set_data_dtype(self, _dtype):
        return None


def _load_routes(monkeypatch, fail_genes=False, roi_raise=False):
    class FakeToolbox:
        aal_code_to_label = {1: "A"}

        def inspect_data(self, file_path):
            return {"path": file_path or "temp_data/in.nii.gz", "has_file": True}

        def build_aal_roi_mask_img(self, ids, weights=None):
            if roi_raise:
                raise RuntimeError("boom")
            return object()

        def _load_gene_names(self, _path):
            if fail_genes:
                raise RuntimeError("no genes")
            return ["G"]

        def _ensure_ref_mni_path(self):
            p = Path("temp_data") / "ref_mni.nii.gz"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"x")
            return str(p)

    async def _planner_agent(_query, _inspection):
        yield {"type": "planner_finish", "plan": {"pipeline": [], "direct_response": "ok"}}

    async def _executer_agent(_plan, _path):
        yield {"type": "executer_finish", "final_results": {"answer": "ok"}}

    monkeypatch.setitem(sys.modules, "app.core.toolbox", make_module("app.core.toolbox", toolbox=FakeToolbox()))
    monkeypatch.setitem(sys.modules, "app.agents.planner", make_module("app.agents.planner", planner_agent=_planner_agent))
    monkeypatch.setitem(sys.modules, "app.agents.executer", make_module("app.agents.executer", executer_agent=_executer_agent))

    return import_fresh("app.api.routes")


@pytest.mark.api
def test_preview_success_and_error(monkeypatch):
    routes = _load_routes(monkeypatch)

    src = Path("temp_data") / "ok.nii.gz"
    src_raw = Path("temp_data") / "raw"
    src_bad = Path("temp_data") / "bad.nii.gz"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(b"x")
    src_raw.write_bytes(b"x")
    src_bad.write_bytes(b"x")

    def _save(_img, dst):
        Path(dst).write_bytes(b"out")

    monkeypatch.setattr(routes.nib, "load", lambda *_a, **_k: Img3D())
    monkeypatch.setattr(routes.nib, "Nifti1Image", lambda *a, **k: FakeOut())
    monkeypatch.setattr(routes.nib, "save", _save)

    ok = asyncio.run(routes.preview_nifti("ok.nii.gz"))
    assert ok.status_code == 200
    ok_raw = asyncio.run(routes.preview_nifti("raw"))
    assert ok_raw.status_code == 200

    monkeypatch.setattr(routes.nib, "load", lambda *_a, **_k: Img2D())
    with pytest.raises(Exception):
        asyncio.run(routes.preview_nifti("bad.nii.gz"))


@pytest.mark.api
def test_roi_mask_ids_empty_and_internal_error(monkeypatch):
    routes = _load_routes(monkeypatch)
    with pytest.raises(Exception):
        asyncio.run(routes.roi_mask(atlas="aal", ids="", weights=None))

    routes2 = _load_routes(monkeypatch, roi_raise=True)
    with pytest.raises(Exception):
        asyncio.run(routes2.roi_mask(atlas="aal", ids="1", weights=None))


@pytest.mark.api
def test_gene_names_fallback_and_index_fallback(monkeypatch):
    routes = _load_routes(monkeypatch, fail_genes=True)
    genes = asyncio.run(routes.get_gene_names())
    assert genes == {"genes": []}

    class _P:
        def __init__(self, p):
            self.p = p

        def exists(self):
            return self.p == "index.html"

        def read_text(self, encoding="utf-8"):
            return "<html>root</html>"

    monkeypatch.setattr(routes, "Path", _P)
    root = asyncio.run(routes.read_index())
    assert root.status_code == 200

    class _P2(_P):
        def exists(self):
            return False

    monkeypatch.setattr(routes, "Path", _P2)
    root2 = asyncio.run(routes.read_index())
    assert root2.status_code == 200


@pytest.mark.api
def test_neuro_json_encoder_branches(monkeypatch):
    routes = _load_routes(monkeypatch)
    np = pytest.importorskip("numpy")

    large = np.zeros(1001)
    encoded_large = json.dumps({"x": large}, cls=routes.NeuroJSONEncoder)
    assert "Large Numpy Array" in encoded_large
    small = np.array([1, 2, 3])
    encoded_small = json.dumps({"x": small}, cls=routes.NeuroJSONEncoder)
    assert "[1, 2, 3]" in encoded_small

    class _NiftiLike:
        shape = (3, 3, 3)
        affine = type("A", (), {"shape": (4, 4)})()
        header = True

        def get_fdata(self):
            return [1]

    encoded_nifti = json.dumps({"x": _NiftiLike()}, cls=routes.NeuroJSONEncoder)
    assert "Nifti1Image Object" in encoded_nifti

    class _Other:
        pass

    encoded_other = json.dumps({"x": _Other()}, cls=routes.NeuroJSONEncoder)
    assert "_Other" in encoded_other
