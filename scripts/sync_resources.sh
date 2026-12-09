#!/bin/bash

# download the test resources in info.test_resources of _viash.yaml (LaminDB and S3)
set -e
cd "$(git rev-parse --show-toplevel)"

if command -v uv > /dev/null; then
  uv run scripts/sync_resources.py
else
  echo "Install uv (https://docs.astral.sh/uv/), or run 'python scripts/sync_resources.py' in an environment with lamindb==2.12.2 and pyyaml."
  exit 1
fi
