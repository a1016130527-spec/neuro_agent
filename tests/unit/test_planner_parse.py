import pytest

from tests.conftest import import_fresh


@pytest.mark.unit
@pytest.mark.asyncio
async def test_parse_plan_from_valid_json():
    planner = import_fresh("app.agents.planner")
    raw = '{"pipeline": [{"step": 1, "action": "inspect_data", "parameters": {}}]}'

    parsed = await planner._parse_plan_from_text(raw)

    assert isinstance(parsed, dict)
    assert "pipeline" in parsed
    assert parsed["pipeline"][0]["action"] == "inspect_data"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_parse_plan_from_mixed_text_uses_robust_extractor():
    planner = import_fresh("app.agents.planner")
    raw = "prefix text```json\n{\"pipeline\": [{\"step\": 1, \"action\": \"inspect_data\", \"parameters\": {}}]}\n```suffix"

    parsed = await planner._parse_plan_from_text(raw)

    assert parsed["pipeline"][0]["step"] == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_parse_plan_falls_back_to_fix_json(monkeypatch):
    planner = import_fresh("app.agents.planner")

    async def _fake_fix(_raw_text):
        return {"pipeline": [{"step": 9, "action": "generate_report", "parameters": {}}]}

    monkeypatch.setattr(planner, "_fix_json_with_llm", _fake_fix)

    parsed = await planner._parse_plan_from_text("not-json-at-all")

    assert parsed["pipeline"][0]["step"] == 9
