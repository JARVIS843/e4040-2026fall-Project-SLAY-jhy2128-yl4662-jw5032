#!/usr/bin/env bash
set -eu
cd -- "$(dirname -- "$0")"
mkdir -p logs
if [[ "${1:-}" == --smoke ]]; then
    exec ../.venv/bin/python -B -u overnight.py --smoke
fi
if [[ $# != 0 ]]; then
    echo 'Usage: bash overnight.sh [--smoke]' >&2
    exit 2
fi
tmux new-session -d -s option-c-overnight -c "$PWD" \
  'exec ../.venv/bin/python -B -u overnight.py >> logs/overnight.log 2>&1'
echo "Queue launched. See $PWD/logs/overnight.log"
