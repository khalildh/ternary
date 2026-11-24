#!/bin/sh
# Step 2c's second sweep (docs/verified_selftrain.md "Step 2c"): capacity, heads and the carry scratchpad.
export TERN_NO_GPU=1 TERN_THREADS=2 PYTHONPATH=.
O=docs/results/verified_selftrain/step2c
S=scripts/research_selftrain3/sweep.py
nice uv run python $S --kind col,colc --D 8 --F 4,8 --steps 40000 --seeds 2 --out $O/sweep2a.json
nice uv run python $S --kind col,colc --D 8,16 --H 4 --steps 40000 --seeds 2 --out $O/sweep2b.json
