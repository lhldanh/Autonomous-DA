#!/usr/bin/env bash
# Assemble the Hugging Face Space tree in $1: tracked files only (git ls-files), never .env or
# data/. The layout matches the repository, so infra/Dockerfile.replay works unchanged as ./Dockerfile.
set -euo pipefail
out="${1:?usage: stage.sh <output dir>}"
cd "$(git rev-parse --show-toplevel)"
mkdir -p "$out"
git ls-files -z -- pyproject.toml uv.lock LICENSE apps dataworker demo/fixtures \
  | rsync -a --from0 --files-from=- ./ "$out"/
cp infra/Dockerfile.replay "$out/Dockerfile"
cp deploy/hf-space/README.md "$out/README.md"
