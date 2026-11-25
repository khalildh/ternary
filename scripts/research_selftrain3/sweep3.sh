#!/bin/sh
# Step 2c's third sweep (docs/verified_selftrain.md "Step 2c"): the column formats whose every column reads the same
# relative offsets (colx: carry tokens that restate the op; colr: also result digits as their own tokens).
export TERN_NO_GPU=1 TERN_THREADS=2 PYTHONPATH=.
O=docs/results/verified_selftrain/step2c
S=scripts/research_selftrain3/sweep.py
nice uv run python $S --kind colx,colr --D 8 --F 4 --steps 40000 --seeds 4 --out $O/sweep3a.json
nice uv run python $S --kind colr --D 8 --F 4 --H 4 --lr 1,4 --steps 40000 --seeds 2 --out $O/sweep3b.json
