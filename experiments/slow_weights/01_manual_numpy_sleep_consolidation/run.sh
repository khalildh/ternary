#!/bin/sh
# Single-threaded, bounded run. Usage: sh run.sh  (from this folder)
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=${PY:-/opt/homebrew/bin/python3.11}
"$PY" -m unittest -v test_slowweights 2>&1 | tee test_output.txt
"$PY" slowweights.py out 2>&1 | tee run_output.txt
