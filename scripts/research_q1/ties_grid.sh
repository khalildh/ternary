#!/bin/sh
# Q1: TIES merging of two latent-free ternary forks (docs/ties_merge.md, table 1) with the trits' accumulator
# float32 (the published runs: phase0/optim.LatentFree, acc_frac -1), whole-level trit2 (acc_frac 0) and fine
# (acc_frac 5). Same synthetic corpus, tiny preset and settings as the published table 1, MLX (the CPU backend
# works on Linux: uv pip install "mlx[cpu]"). One shared base (float accumulators, as published), then forks per
# setting; no joint model (--skip-joint: the upper bound, 2000 more steps per setting, is not needed to compare).
# usage: sh scripts/research_q1/ties_grid.sh > ties_grid.log
set -e
PY="${PY:-.venv/bin/python}"
B="--preset tiny --batch-size 16 --seq-len 64 --entities 10 --eval-tokens 16384"
while pgrep -f "name q1-tm-base" > /dev/null; do sleep 20; done   # (a base already being trained)
[ -f runs/q1-tm-base/base.safetensors ] || \
  timeout 3600 $PY -m phase2.ties_merge --name q1-tm-base $B --base-steps 1000 --methods ties --heal-steps 0 \
    --fork-steps 1 --skip-joint
F="$B --fork-steps 1000 --fact-frac 0.75 --heal-steps 150 --base runs/q1-tm-base/base.safetensors --set lr=0.01 --skip-joint"
for cfg in "0.05 -1" "0.05 0" "0.05 5" "0.2 0" "0.2 5" "0.2 -1"; do
  set -- $cfg
  timeout 5400 $PY -m phase2.ties_merge --name q1-tm-tau$1-acc$2 $F --set tau=$1 --set acc_frac=$2
done
