#!/usr/bin/env bash
# Run from a fresh directory on macOS/Linux with uv already installed.
# Installs the verified 0.4.0 candidate, not the published 0.3.0 release.
set -euo pipefail

if ! command -v uv >/dev/null 2>&1; then
  printf '%s\n' 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/' >&2
  exit 1
fi

if [[ -e .venv || -e quickstart-results ]]; then
  printf '%s\n' 'Use a fresh directory without .venv or quickstart-results.' >&2
  exit 1
fi

uv venv --python 3.13.7 .venv
uv pip install --python .venv/bin/python --torch-backend cpu \
  -r https://raw.githubusercontent.com/cercanasystems/whirld/b817fe333be33a6ce96d417915a39a323e2aae37/requirements-quickstart.txt \
  'whirld[remoteclip] @ https://github.com/cercanasystems/whirld/archive/b817fe333be33a6ce96d417915a39a323e2aae37.zip'
.venv/bin/whirld doctor
.venv/bin/whirld demo --output quickstart-results

printf '%s\n' 'Open quickstart-results/preview.html in your browser.'
