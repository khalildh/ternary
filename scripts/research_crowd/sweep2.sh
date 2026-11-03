#!/bin/sh
# Second sweep for docs/crowd_training.md: equal wall-clock (every worker takes 2400 steps, so K workers see K times
# the examples) and a larger outer step. Lines: mode K local frac total outer seed.
JOBS=${1:-2}
{
for s in 1 2; do
  echo "sync 4 1 5 9600 100 $s"
  echo "lam 4 16 5 9600 100 $s"
  echo "lam 4 64 5 9600 100 $s"
  echo "sync 16 1 5 38400 100 $s"
  echo "lam 16 16 5 38400 100 $s"
  echo "lam 16 64 5 38400 100 $s"
  for o in 200 400; do
    echo "lam 4 16 5 2400 $o $s"
    echo "lam 16 16 5 2400 $o $s"
    echo "lam 16 16 5 38400 $o $s"
  done
done
} | xargs -P "$JOBS" -L 1 sh -c '
  out=runs/crowd/x_$0_K$1_H$2_F$3_T$4_o$5_s$6.txt
  [ -s "$out" ] && grep -q RESULT "$out" && exit 0
  TERN_THREADS=1 build/crowd_sim $0 $1 $2 $3 $4 $5 $6 2 128 data/evo_full 4 > "$out"
'
