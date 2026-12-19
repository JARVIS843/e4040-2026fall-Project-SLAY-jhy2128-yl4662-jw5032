#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
export PYTHONDONTWRITEBYTECODE=1
export XDG_CACHE_HOME="$PWD/.cache" MPLCONFIGDIR="$PWD/.cache/matplotlib"
export CUDA_CACHE_PATH="$PWD/.cache/cuda" TMPDIR="$PWD/.cache/tmp"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
exec ../.venv/bin/python -B -u continue_training.py "$@"
