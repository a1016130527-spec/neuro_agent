#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${ROOT_DIR}/.venv"
PYTHON_BIN="${PYTHON_BIN:-python3}"
COVERAGE_THRESHOLD="${COVERAGE_THRESHOLD:-95}"
AUTO_INSTALL="${AUTO_INSTALL:-0}"
# 多模块门禁（格式: "module:threshold module:threshold ...")
# 如需全 95%，可临时覆盖：
#   COVERAGE_GATES="app.api.routes:95 app.agents.executer:95 app.agents.planner:95" scripts/ci.sh
COVERAGE_GATES="${COVERAGE_GATES:-app.api.routes:95 app.agents.executer:35 app.agents.planner:17}"

cd "$ROOT_DIR"

if [ ! -d "$VENV_DIR" ]; then
  "$PYTHON_BIN" -m venv "$VENV_DIR"
fi

# shellcheck disable=SC1091
source "$VENV_DIR/bin/activate"

if ! python - <<'PY'
import importlib
mods = ["pytest", "pytest_asyncio", "pytest_cov", "fastapi", "httpx", "ruff", "python_multipart"]
missing = []
for m in mods:
    try:
        importlib.import_module(m)
    except Exception:
        missing.append(m)
if missing:
    raise SystemExit("missing:" + ",".join(missing))
PY
then
  if [ "$AUTO_INSTALL" = "1" ]; then
    python -m pip install --upgrade pip setuptools wheel
    python -m pip install -r requirements-dev.txt
  else
    echo "Missing test dependencies in .venv."
    echo "Run: AUTO_INSTALL=1 scripts/ci.sh"
    exit 2
  fi
fi

ruff check tests

if [ "${RUN_REAL_INTEGRATION:-0}" = "1" ]; then
  if ! python - <<'PY'
import importlib.util
raise SystemExit(0 if importlib.util.find_spec("bct") else 1)
PY
  then
    echo "RUN_REAL_INTEGRATION=1 requires module 'bct' (package: bctpy)."
    echo "Install in .venv first, then rerun:"
    echo "  source .venv/bin/activate && pip install bctpy"
    exit 3
  fi
fi

for gate in $COVERAGE_GATES; do
  module="${gate%%:*}"
  threshold="${gate##*:}"
  echo "== Coverage gate: ${module} >= ${threshold}% =="
  python -m pytest -m "not integration_real" \
    --cov="$module" \
    --cov-report=term-missing \
    --cov-fail-under="$threshold"
done

if [ "${RUN_REAL_INTEGRATION:-0}" = "1" ]; then
  python -m pytest -m "integration_real" -rs
fi
