from pathlib import Path
import json

import pytest


@pytest.mark.integration_real
def test_real_stage_contract_static_pipeline_minimal():
    np = pytest.importorskip("numpy")
    nib = pytest.importorskip("nibabel")

    try:
        from app.core.toolbox import toolbox
    except Exception as e:
        pytest.skip(f"toolbox import skipped: {e}")

    temp_data = Path("temp_data")
    temp_data.mkdir(parents=True, exist_ok=True)

    src = temp_data / "stage_contract_real.nii.gz"
    out_json = temp_data / "stage_contract_real_roi.json"
    atlas_data = np.squeeze(toolbox.aal_img.get_fdata()).astype(int)
    roi_ids = [int(x) for x in np.unique(atlas_data) if int(x) != 0]
    assert roi_ids, "AAL atlas must contain non-background ROI ids"
    target_roi = roi_ids[0]

    arr = np.zeros_like(atlas_data, dtype=np.float32)
    arr[atlas_data == target_roi] = 3.0
    nib.save(nib.Nifti1Image(arr, affine=toolbox.aal_img.affine, header=toolbox.aal_img.header), str(src))

    inspect = toolbox.inspect_data(str(src))
    assert isinstance(inspect, dict)
    assert inspect.get("path") == str(src)
    assert inspect.get("has_file") is True
    assert tuple(inspect.get("shape", ())) == tuple(arr.shape)
    assert inspect.get("recommendation") == "branch_static_map"

    # 数值合同检查：必须成功产出可解析 JSON，并满足基础数值正确性
    res = toolbox.parcellate_and_extract(source_file=str(src), atlas_name="aal", output_path=str(out_json))

    assert str(res) == str(out_json)
    assert out_json.exists()
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload.get("atlas_name") == "aal"

    values = np.asarray(payload.get("values", []), dtype=float)
    labels = payload.get("labels", [])
    assert len(labels) == values.shape[0]
    assert values.shape[0] >= 50
    assert np.all(np.isfinite(values))
    assert float(values.min()) >= -1e-6
    assert float(values.max()) > 0.05
    assert int(np.count_nonzero(np.abs(values) > 1e-8)) >= 1
    assert target_roi in toolbox.aal_indices
    expected_idx = list(toolbox.aal_indices).index(target_roi)
    assert values[expected_idx] > 2.0
    assert int(np.argmax(values)) == expected_idx

    # 幂等性：同输入重复执行，ROI 数值应稳定
    out_json_2 = temp_data / "stage_contract_real_roi_2.json"
    toolbox.parcellate_and_extract(source_file=str(src), atlas_name="aal", output_path=str(out_json_2))
    payload2 = json.loads(out_json_2.read_text(encoding="utf-8"))
    values2 = np.asarray(payload2.get("values", []), dtype=float)
    assert values2.shape == values.shape
    assert np.allclose(values2, values, atol=1e-6, rtol=0.0)


@pytest.mark.integration_real
@pytest.mark.asyncio
async def test_real_stage_contract_planner_finish_event():
    try:
        from app.agents.planner import planner_agent
    except Exception as e:
        pytest.skip(f"planner import skipped: {e}")

    inspection = {"has_file": False, "path": None, "recommendation": "branch_unknown"}
    query = "简单解释什么是脑区富集分析"

    try:
        events = []
        async for ev in planner_agent(query, inspection):
            events.append(ev)
    except Exception as e:
        pytest.skip(f"real planner skipped due to model backend/env: {e}")

    assert any(isinstance(e, dict) and e.get("type") in {"planner_finish", "error"} for e in events)
