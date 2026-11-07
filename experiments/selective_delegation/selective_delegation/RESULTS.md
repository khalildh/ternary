Selective delegation (2026-11-07 01:05-01:30 ET, Mac CPU, driver.py PID queue <=3 single-thread workers).
Stage A shared ckpt per seed (identical saved traces splits/stageA_traces.json, 2000 updates x 64). Competence LOW:
val direct success s0 .113 / s1 .123 (S1 .26/.20, S4 .035/.082) -> comparison NOT fair/meaningful; tool competence is the bottleneck.
Stage B: best-of-4 own-model rollouts on 2000 train requests, reward = success - 0.02*units; 600 FT updates; val-only selection.
selective s0/s1 and noask s0 picked FT step 0 (= Stage A ckpt, val never improved); noask s1 picked step 600.
=> selective models are identical to the Stage-A mixed-imitation model; no learned selectivity demonstrated.
Rewarded candidates when ask was allowed: chose direct 341/305, ask 113/127, none-correct 1546/1568 (s0/s1).
Files: SUMMARY.txt, res_*.json, trees_*.json, chosen_trees_*.json, ftinfo_*.json, competence_stageA_*.json, logs.
