#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ ! -x .venv/bin/python ]]; then
  printf '%s\n' 'Project virtual environment not found. Follow docs/getting-started.md to install dependencies.' >&2
  exit 1
fi

npm --prefix frontend run build
exec .venv/bin/python -m easy_classifiers serve "$@"
