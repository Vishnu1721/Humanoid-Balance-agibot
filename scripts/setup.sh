#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
repo=vendor/A3-A3U-robot-model
revision=4a7d69bd5d09a1d4f92e3954dcd60bfbb98d2a77
if [[ ! -d "$repo/.git" ]]; then
  mkdir -p vendor
  git clone --depth 1 --filter=blob:none --sparse https://github.com/AgibotTech/A3-A3U-robot-model.git "$repo"
fi
if [[ "$(git -C "$repo" rev-parse HEAD)" != "$revision" ]]; then
  git -C "$repo" fetch --depth 1 origin "$revision"
  git -C "$repo" checkout --detach "$revision"
fi
git -C "$repo" sparse-checkout set a3_ultra_t3d0
uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt
