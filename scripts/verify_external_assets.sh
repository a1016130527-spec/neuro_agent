#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STORE="${NEURO_AGENT_STORE:-$HOME/data/neuro_agent}"

cd "$REPO_DIR"

need_link() {
  local p="$1"
  if [ ! -L "$p" ]; then
    echo "❌ $p is not a symlink. Run scripts/bootstrap_external_assets.sh"
    exit 1
  fi
  if [ ! -e "$p" ]; then
    echo "❌ $p symlink exists but target missing."
    echo "   Expected target under: $STORE"
    exit 1
  fi
}

need_link model_weights
need_link data
need_link temp_data
need_link BAT_V1.1
need_link .venv
need_link unsloth_env
need_link nibabel-nitest-cifti2-master

# sanity checks
if [ ! -x "./.venv/bin/python" ]; then
  echo "❌ .venv python not found at ./.venv/bin/python"
  exit 1
fi

echo "✅ External assets look good."
