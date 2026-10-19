#!/bin/sh
# Q1: trit SAM and its trit baselines, F = 0 vs F = 5, at the published scale (60 epochs, 3 seeds; docs/sam.md).
# usage: sh scripts/research_q1/sam_grid.sh SAM_ROOT > sam_grid.log   (see sam_frac.py for SAM_ROOT)
R="$1"
run() { timeout 1200 uv run --with scikit-learn python scripts/research_q1/sam_frac.py "$R" "$@" 2>&1 | grep RESULT; }
for seed in 1 2 3; do
  for frac in 0 5; do
    for mode in sam bp fa kp; do run $mode $seed $frac 60; done
    run sam $seed $frac 60 4
  done
done
# the gain, F = 5 (fewer flips may want a larger gain) and F = 0
for seed in 1 2 3; do
  for frac in 0 5; do
    for eta in 1500 6000 12000; do run sam $seed $frac 60 1 $eta; done
  done
done
