#!/usr/bin/env bash
# Run one line of arguments to evo/ternary_evo.py per line of a file, $JOBS at a time, one thread each.
#   evo/sweep.sh configs.txt [jobs]
# Each line: --method M --tag _name [--key value ...]; logs go to runs/evo/logs/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
JOBS=${2:-2}
mkdir -p runs/evo/logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
grep -v '^\s*\(#\|$\)' "$1" | xargs -P "$JOBS" -I{} bash -c \
  'args="{}"; name=$(echo "$args" | tr -s " " | tr " /" "__" | tr -d "-"); '"$PY"' evo/ternary_evo.py $args > runs/evo/logs/$name.log 2>&1; tail -n 1 runs/evo/logs/$name.log'
