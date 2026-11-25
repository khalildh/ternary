#!/bin/sh
set -eu
# Portable sequential replacement; no process-name polling.
P=${PYTHON:-python3}
for s in 0 1 2; do
 for a in T1 T4 T8 halt; do "$P" rm.py "$a" "$s" 3000 > "log_${a}_s$s.txt" 2>&1; done
done
