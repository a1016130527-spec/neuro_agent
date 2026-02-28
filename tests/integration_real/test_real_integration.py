import asyncio
from pathlib import Path

import pytest


@pytest.mark.integration_real
def test_real_routes_import_and_info():
    try:
        from app.api import routes
    except Exception as e:
        pytest.skip(f"real import skipped: {e}")

    info = asyncio.run(routes.get_sys_info())
    assert isinstance(info, dict)
    assert isinstance(info.get("model_name"), str)
    assert info.get("model_name", "").strip()


@pytest.mark.integration_real
def test_real_preview_and_report_roundtrip(tmp_path):
    np = pytest.importorskip("numpy")
    nib = pytest.importorskip("nibabel")

    try:
        from app.api import routes
    except Exception as e:
        pytest.skip(f"real routes skipped: {e}")

    temp_data = Path("temp_data")
    temp_data.mkdir(parents=True, exist_ok=True)

    src = temp_data / "integration_real_src.nii.gz"
    arr = np.ones((5, 5, 5), dtype=np.float32)
    img = nib.Nifti1Image(arr, affine=np.eye(4))
    nib.save(img, str(src))

    preview = asyncio.run(routes.preview_nifti(src.name))
    assert preview.status_code == 200
    assert Path(preview.path).exists()
    preview_img = nib.load(preview.path)
    preview_data = np.asarray(preview_img.get_fdata(), dtype=np.float32)
    assert preview_data.shape == arr.shape
    assert np.all(np.isfinite(preview_data))
    assert np.allclose(preview_data, arr, atol=1e-6, rtol=0.0)

    report_dir = temp_data / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    report = report_dir / "integration_real_report.html"
    report.write_text("<h1>integration-real</h1>", encoding="utf-8")

    report_resp = asyncio.run(routes.get_report(report.name))
    assert report_resp.status_code == 200
    assert Path(report_resp.path).exists()
    assert Path(report_resp.path).read_text(encoding="utf-8") == "<h1>integration-real</h1>"
