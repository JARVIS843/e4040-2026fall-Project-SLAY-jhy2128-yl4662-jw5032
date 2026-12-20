#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
export PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$PWD/.cache"
export MPLCONFIGDIR="$PWD/.cache/matplotlib" CUDA_CACHE_PATH="$PWD/.cache/cuda" TMPDIR="$PWD/.cache/tmp"
mkdir -p logs "$TMPDIR" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
if [[ ${1-} == --handoff-c9 ]]; then
    exec ../.venv/bin/python -B -u handoff_c9.py
fi
if [[ $# == 0 ]]; then
    tmux new-session -d -s option-c-followup -c "$PWD" \
        'exec bash followup.sh --foreground >> logs/followup.log 2>&1'
    echo "Started option-c-followup. See $PWD/logs/followup.log"
    exit 0
fi
if [[ "$1" == --foreground ]]; then
    shift
fi
exec ../.venv/bin/python -B -u followup_queue.py "$@"
