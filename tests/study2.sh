#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
build/convergence > "$tmp/check.csv"
test "$(wc -l < "$tmp/check.csv")" -eq 217
for i in 0 1; do
  python3 study2/run.py smoke "$tmp/run" --shards 2 --index "$i"
done
python3 study2/run.py smoke "$tmp/run"
python3 study2/analyze.py "$tmp/run"
test -s "$tmp/run/plots/weak_D8.pdf"
python3 study2/run.py smoke "$tmp/static" --schedule static
python3 - "$tmp" <<'PY'
import sys,json
from pathlib import Path
root=Path(sys.argv[1])
for path in (root/'run').glob('[0-9]*.json'):
    a,b=[json.loads(p.read_text()) for p in (path,root/'static'/path.name)]
    assert a['rows'][0]['best']==b['rows'][0]['best']
print('Scheduling, resume, equivalence and plots PASS')
PY
rm "$tmp/run/000000.json"
if python3 study2/analyze.py "$tmp/run" 2>"$tmp/error"; then exit 1; fi
grep -q 'Incomplete campaign' "$tmp/error"
