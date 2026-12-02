#!/usr/bin/env bash
# Local dev entry point for MovieHub.
set -e
PY=".venv-linux/bin/python"
if [ ! -x "$PY" ]; then PY=".venv/bin/python"; fi
if [ ! -x "$PY" ]; then PY="python3"; fi
exec "$PY" app/app.py
