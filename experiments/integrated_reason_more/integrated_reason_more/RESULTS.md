Integrated reason_more in the tool-registry controller (2026-11-06, 22:34-22:48 ET, Mac CPU, 9 parallel 1-thread runs).
NEW interface (not in earlier prototypes): action loop call(slot,x_ref,y_ref) | ask(clause) | result(ref) + latent reason_more steps.
Arms (identical params 168,277, data, splits, 3000 steps x 64, seeds 0-2): off=1 deliberation step/decision, fixed=3, learned=1..3 halting (cost 0.01/extra step).
External actions supervised from expert traces (behavior cloning); reason_more unsupervised. Ask clause split by fixed delimiter (runtime).
All arms picked the final step (still improving = undertrained). Learned halting collapsed to 0 reason_more at inference. Ask used 0-7%.
No arm consistently better; off had highest 3-seed mean on hard sets. Full numbers SUMMARY.txt; traces traces_*.json.
