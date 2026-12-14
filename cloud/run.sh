#!/usr/bin/env bash
# No resource creation, deletion or billing operations.
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
p=${MAX_P:-32}
mode=${1:-pilot}
case "$mode" in
  smoke|pilot|paper)
    bash cloud/check_hardware.sh "$p"
    python cpso.py parallel "$mode" --max-p "$p" --bind
    if [[ $mode == pilot ]]; then python cpso.py parallel estimate; fi
    ;;
  select)
    bash cloud/check_hardware.sh "$p"
    python cpso.py parallel select --profile "${2:-pilot}"
    ;;
  pso)
    bash cloud/check_hardware.sh "$p"
    shift
    python cpso.py pso "$@"
    ;;
  *) echo 'Usage: bash cloud/run.sh smoke|pilot|paper|select PROFILE|pso PROFILE [--suite ...]'; exit 2;;
esac
echo "Done. VM still running. Save results and stop it from Cloud Shell."
