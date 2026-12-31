#!/usr/bin/env bash
# Door 17 — Paket K: Verifikation.
#   pytest tests/ -q  (grün = OK)
#   git status --short .  (dirtiness-Snapshot des Submission-Verzeichnisses)
#   echo OK
# Exit non-zero bei pytest-Failure. Aufruf: bash scripts/verify.sh
set -euo pipefail

cd "$(dirname "$0")/.."
SUB="$(pwd)"

.venv/bin/python -m pytest tests/ -q
git -C "$SUB" status --short .
echo OK