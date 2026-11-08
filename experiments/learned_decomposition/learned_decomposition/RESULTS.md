Learned decomposition pilot (2026-11-07 00:40-00:59 ET, Mac CPU, 4 concurrent 1-thread runs; runner's `wait -n` unsupported -> 4th run started at once, not staggered).
Unified head [reason_more, call, ask, result]; ask = learned start/end token pointers + learned input ref; runtime slices tokens generically; no delimiter/gold spans at inference (test_lds.py).
Global budget: 1 unit per context encode (each child) + 1 per decision, shared parent+children. Tools counted separately.
Arms: ask (BC on varied example decompositions incl. direct) vs noask (direct traces only), same arch/params 194,104, 2500 updates x 64, seeds 0,1. Ask arm trains on 37k contexts (24k parents + ~13k children) vs 24k.
Trace sampling used Python hash() (per-process randomized) -> trace choice not bit-reproducible.
Result: undertrained; noask far better (S4_seen 0.50/0.12 vs ask 0.12/0.09). Ask spans clause-aligned ~90-99%, but tool choice is weak. See SUMMARY.txt, trees_*.json.
