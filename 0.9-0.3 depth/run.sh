#!/usr/bin/env bash
set -euo pipefail
experiment_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repository="$(dirname -- "$experiment_dir")"
exec "$repository/.venv/bin/python" -u "$experiment_dir/run.py" "$@"
