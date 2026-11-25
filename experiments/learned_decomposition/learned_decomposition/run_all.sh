#!/bin/sh
set -eu
# Portable sequential replacement; avoids unsupported wait -n.
P=${PYTHON:-python3}
for s in 0 1; do
 for a in ask noask; do "$P" lds.py "$a" "$s" 2500 > "log_${a}_s$s.txt" 2>&1; done
done
