#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STORE="${NEURO_AGENT_STORE:-$HOME/data/neuro_agent}"

mkdir -p "$STORE"/{model_weights,data,temp_data,bat,venvs,testdata}

link() {
  local target="$1"
  local linkpath="$2"
  if [ -L "$linkpath" ] || [ -e "$linkpath" ]; then
    rm -rf "$linkpath"
  fi
  ln -s "$target" "$linkpath"
}

cd "$REPO_DIR"

link "$STORE/model_weights" "model_weights"
link "$STORE/data"          "data"
link "$STORE/temp_data"     "temp_data"
link "$STORE/bat/BAT_V1.1"  "BAT_V1.1"
link "$STORE/venvs/neuro_agent_venv" ".venv"
link "$STORE/venvs/unsloth_env"      "unsloth_env"
link "$STORE/testdata/nibabel-nitest-cifti2-master" "nibabel-nitest-cifti2-master"

echo "✅ External assets linked."
echo "STORE=$STORE"
