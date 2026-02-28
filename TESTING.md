# Testing Guide

## 1) Install local hooks (once)

```bash
scripts/install_hooks.sh
```

After this, every `git push` will run local CI via `.githooks/pre-push`.

## 2) Run local CI manually

```bash
scripts/ci.sh
```

This runs:
- dependency bootstrap in `.venv`
- `ruff check`
- multi-module coverage gates on:
  - `app.api.routes` (>=95)
  - `app.agents.executer` (>=35, current baseline)
  - `app.agents.planner` (>=17, current baseline)
  - all with `pytest -m "not integration_real"`

If dependencies are missing, install once with:

```bash
AUTO_INSTALL=1 scripts/ci.sh
```

You can override gates, for example:

```bash
COVERAGE_GATES="app.api.routes:95 app.agents.executer:95 app.agents.planner:95" scripts/ci.sh
```

## 3) Run real integration tests

```bash
RUN_REAL_INTEGRATION=1 scripts/ci.sh
```

Only tests marked with `integration_real` are executed in that extra stage.

## 4) Marker-based test selection

```bash
pytest -m unit
pytest -m api
pytest -m smoke
pytest -m integration_real
```
