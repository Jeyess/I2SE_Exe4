#!/bin/sh
# Double-click in Finder: starts the Amazing Race web launcher in your browser.
cd "$(dirname "$0")" || exit 1
if [ -x .venv/bin/python ]; then PY=.venv/bin/python
elif command -v python3 >/dev/null 2>&1; then PY=python3
else PY=python
fi
exec "$PY" src/launcher.py "$@"
