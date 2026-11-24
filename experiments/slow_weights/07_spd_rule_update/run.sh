#!/bin/sh
set -e
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PY=${PY:-/opt/homebrew/bin/python3.11}
"$PY" -m unittest -v test_spd 2>&1 | tee test_output.txt
"$PY" pilot.py pilot_out 2>&1 | tee pilot_output.txt
"$PY" experiment.py out pilot_out/pilot.json 2>&1 | tee run_output.txt
"$PY" validate.py out > validation_output.txt 2>&1
"$PY" summarize.py out/results.json > summary.json
echo done
