Unified action softmax [reason_more, call, ask, result] in the tool-registry controller (2026-11-06, 23:02-23:25 ET, Mac CPU, 9 runs x 1 thread).
Unit test: test_unified.py (single 4-way head, no halt params, reason_more changes only workspace h). PASSED.
Arms, same params/data/4000 updates x 64/seeds 0-2: noreason (reason_more masked), fixed (runtime forces 2 extra workspace steps per external action), unified (model chooses; cap 2 consecutive).
Training: external actions behavior-cloned from expert traces; reason_more count latent & marginalized (no labels, no step penalty).
Ask: parent chooses clause q0/q1; runtime splits request at fixed ', and after that ,' delimiter; child = same weights, no ask, <=6 decisions.
fixed_s1 crashed at test eval (r3 token); re-evaluated saved checkpoint with eval_fixed_s1.py (OOV-history + ref-mask patches, eval only).
All arms still improving at 4000 (best = last checkpoint). Results: SUMMARY.txt, traces_*.json, res_*.json.
