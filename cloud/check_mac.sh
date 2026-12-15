#!/usr/bin/env bash
# Independent output folder, so a previous smoke test can be preserved.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f .venv/bin/activate ]]; then source .venv/bin/activate; fi
python cpso.py test
python cpso.py parallel paper --max-p 32 --plan
out=$(mktemp -d results/check-d100-XXXXXX)
python -m python.study2.run smoke "$out" --max-p 2
python -m python.study2.analyze "$out"
echo "SMOKE OK: $out"
