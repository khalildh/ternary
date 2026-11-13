#!/bin/sh
# Step 2c's fourth sweep (docs/verified_selftrain.md "Step 2c"): colr at D = 8, H = 2: steps, F, lr; D = 16 for reference.
export TERN_NO_GPU=1 TERN_THREADS=2 PYTHONPATH=.
O=docs/results/verified_selftrain/step2c
S=scripts/research_selftrain3/sweep.py
nice uv run python $S --procs 3 --kind colr --D 8 --F 4 --steps 80000 --seeds 3 --seed0 4 --points 8 --out $O/sweep4a.json
nice uv run python $S --procs 3 --kind colr --D 8 --F 8 --steps 40000 --seeds 3 --seed0 4 --out $O/sweep4b.json
nice uv run python $S --procs 3 --kind colr --D 8 --F 4 --lr 0.5,2 --steps 40000 --seeds 3 --seed0 4 --out $O/sweep4c.json
nice uv run python $S --procs 3 --kind colr --D 16 --F 4 --steps 40000 --seeds 3 --seed0 4 --out $O/sweep4d.json
# sweep 5: the chosen shape (D8 F4 H2 colr, 40k steps) on seeds 4-6 (7 sweep seeds in all with sweep3a's 0-3). F8
# does not build: the lowering's interval bound in the codes' backward passes 2^62 (the spec's proof is tighter).
nice uv run python $S --procs 3 --kind colr --D 8 --F 4 --steps 40000 --seeds 3 --seed0 4 --out $O/sweep5.json
