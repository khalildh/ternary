export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for s in 1 2 3; do
  for v in base tied block sparse4; do
    uv run --project "$(dirname "$0")/../../.." python "$(dirname "$0")/exp.py" $v $s 160 2>/dev/null >> gauge_runs.jsonl &
  done
  wait
done
echo DONE >> gauge_runs.jsonl
