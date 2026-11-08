# Tool-registry-in-weights prototype (standalone, 2026-11-06)
Weights: registry_v1/v2.npz (exact-match key gate K,B + value table V + id readout; frozen, hand-compiled, NOT learned).
External runtime: executor.py (typed CALL <id> (int,int) parser, semantics table) and slot->id mapping.
Learned: controller.py tiny transformer (2 layers, d=64), trained 4000 steps x 256 on v1 tools only; no IDs in input.
Registry verification: 1024/1024 IDs exact (0 mismatches) v1 and v2; list_tools exact; executor 3240/3240; tamper detected.
Controller (3 seeds, 2000 eps each, chance slot = 1/6), right-slot rate with registry supplied:
in-dist 1.00/1.00/1.00; alias 0.957/0.969/0.990; held-out combo 0.746/0.759/0.729; unseen verb 0.445/0.310/0.345.
Absent ~0.16-0.18; shuffled right-slot 0.00-0.13 while following shown description at same rate as supplied accuracy.
Hardcoded exact-match planner: 1.00 everywhere (engineering demo only). See train_s*.log / results_s*.json.
