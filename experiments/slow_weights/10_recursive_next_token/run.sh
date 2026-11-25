#!/bin/sh
# Official bounded evaluation: single-thread CPU, existing numpy/scipy, no installs. Sequential.
set -e
cd "$(dirname "$0")"
PY="${PY:-$(command -v /opt/homebrew/bin/python3.11 || command -v python3)}"  # packaging: Linux fallback; official Mac run used /opt/homebrew/bin/python3.11
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONHASHSEED=0
mkdir -p out
start=$(date +%s)
"$PY" -m unittest -v test_rnt > out/tests.txt 2>&1
"$PY" evaluate.py out trained > out/eval_log.txt 2>&1
"$PY" validate.py out trained > out/validate_log.txt 2>&1
"$PY" summarize.py out/results.json > out/summary.json
end=$(date +%s)
echo "wall_s $((end-start))" > out/run_wall_time.txt
shasum -a 256 out/results.json out/validation.json out/summary.json trained/*.json pilot_out/pilot.json tokens.npz data_meta.json *.py > out/sha256.txt
echo OK
