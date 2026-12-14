#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/hardware
{
  date -u
  uname -srmo
  lscpu
  lscpu -e=CPU,CORE,SOCKET,NODE
  if [[ -f /sys/fs/cgroup/cpu.max ]]; then cat /sys/fs/cgroup/cpu.max; fi
  python3 - "${1:-32}" <<'PY'
import os,sys
from pathlib import Path
from python.study2.run import bind
p=int(sys.argv[1])
if p<1: sys.exit('Invalid worker count')
print('Allowed CPU IDs',sorted(os.sched_getaffinity(0)))
limit=Path('/sys/fs/cgroup/cpu.max')
if limit.exists():
    quota,period=limit.read_text().split()
    if quota!='max' and int(quota)<p*int(period):
        sys.exit('Insufficient cgroup CPU quota')
print('One logical CPU per visible core on one socket:', bind(p))
PY
} 2>&1 | tee "results/hardware/$(date -u +%Y%m%dT%H%M%SZ).log"
