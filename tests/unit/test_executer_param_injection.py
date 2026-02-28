import pytest

from tests.conftest import import_fresh, make_module


@pytest.mark.unit
@pytest.mark.asyncio
async def test_executer_retries_without_source_file(monkeypatch):
    calls = {"count": 0}

    class FakeToolbox:
        trace_log = []

        def no_source_action(self):
            calls["count"] += 1
            return {"ok": True}

    fake_toolbox_mod = make_module("app.core.toolbox", toolbox=FakeToolbox())
    fake_eval_mod = make_module("app.agents.evaluator", evaluator_agent=lambda trace: [])

    monkeypatch.setitem(__import__("sys").modules, "app.core.toolbox", fake_toolbox_mod)
    monkeypatch.setitem(__import__("sys").modules, "app.agents.evaluator", fake_eval_mod)

    executer = import_fresh("app.agents.executer")
    monkeypatch.setattr(executer, "resolve_step_args", lambda x: x)

    plan = {
        "pipeline": [
            {
                "step": 1,
                "action": "no_source_action",
                "parameters": {},
                "output_var": "result",
            }
        ]
    }

    events = []
    async for event in executer.executer_agent(plan, "temp_data/input.nii.gz"):
        events.append(event)

    assert calls["count"] == 1
    assert any(e.get("type") == "executer_finish" for e in events)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_executer_context_variable_linking(monkeypatch):
    seen = {}

    class FakeToolbox:
        trace_log = []

        def consume(self, source_file=None):
            seen["source_file"] = source_file
            return {"_primary": True, "value": 1}

    fake_toolbox_mod = make_module("app.core.toolbox", toolbox=FakeToolbox())
    fake_eval_mod = make_module("app.agents.evaluator", evaluator_agent=lambda trace: [])

    monkeypatch.setitem(__import__("sys").modules, "app.core.toolbox", fake_toolbox_mod)
    monkeypatch.setitem(__import__("sys").modules, "app.agents.evaluator", fake_eval_mod)

    executer = import_fresh("app.agents.executer")
    monkeypatch.setattr(executer, "resolve_step_args", lambda x: x)

    plan = {
        "pipeline": [
            {
                "step": 1,
                "action": "consume",
                "parameters": {"source_file": "uploaded_image"},
                "output_var": "done",
            }
        ]
    }

    async for _ in executer.executer_agent(plan, "temp_data/subject.nii.gz"):
        pass

    assert seen["source_file"] == "temp_data/subject.nii.gz"
