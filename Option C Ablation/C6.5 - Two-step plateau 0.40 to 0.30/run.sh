#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
export PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME="$PWD/../.cache"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" TMPDIR="$XDG_CACHE_HOME/tmp"
mkdir -p logs ../logs "$TMPDIR" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR"
if [[ $# == 0 ]]; then
    tmux new-session -d -s option-c65-040-030 -c "$PWD" \
        'exec bash run.sh --foreground >> logs/training.log 2>&1'
    echo "Started option-c65-040-030. See $PWD/logs/training.log"
    exit 0
fi
if [[ "$1" == --foreground ]]; then
    shift
fi
exec ../../.venv/bin/python -B -u train_variant.py "$@"
