#!/bin/sh
set -eu
cd "$(dirname "$0")"

if [ -n "${CV_PYTHON:-}" ]; then
    interpreter="$CV_PYTHON"
elif [ -x .venv/bin/python ]; then
    interpreter=.venv/bin/python
elif command -v python3 >/dev/null 2>&1; then
    interpreter=python3
else
    interpreter=python
fi

export PYTHONDONTWRITEBYTECODE=1
case "${1:---help}" in
    --pipeline) shift; exec "$interpreter" -B pipeline.py "$@" ;;
    --checkpoints) exec "$interpreter" -B visualization.py "$@" ;;
    --e1a|--e1b|--e[2-9])
        # The custom experiment interface remains available for other seeds and parameters.
        if [ "$#" -gt 1 ]; then exec "$interpreter" -B experiments.py "$@"; fi ;;
esac
exec "$interpreter" -B reproduce.py "$@"
