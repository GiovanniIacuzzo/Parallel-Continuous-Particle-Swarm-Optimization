#!/usr/bin/env bash
# Development test, separate from the production build and measurements.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f .venv/bin/activate ]]; then source .venv/bin/activate; fi
p=${MAX_P:-8}
flags=()
if [[ ${BIND:-0} == 1 ]]; then
    bash cloud/check_hardware.sh "$p"
    flags+=(--bind)
fi
for mode in OFF ON; do
    dest="build/compare-$mode"
    cmake -S . -B "$dest" -DCMAKE_BUILD_TYPE=Release -DCPSO_BULK="$mode"
    cmake --build "$dest" --target scaling --parallel 4
done
python cloud/compare_pool.py --max-p "$p" --repeats "${REPEATS:-4}" \
  --reference build/compare-OFF/scaling --bulk build/compare-ON/scaling \
  --output "results/compare-pool-${p}-$(date -u +%Y%m%dT%H%M%SZ).csv" ${flags[@]+"${flags[@]}"}
