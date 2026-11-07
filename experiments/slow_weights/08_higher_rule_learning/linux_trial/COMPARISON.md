# Linux box trial vs official Mac run (higher_rule_learning)

The Linux run is a **pre-official box trial** of byte-identical code and trained/*.json (Python 3.11.18, numpy 2.4.3, scipy 1.17.1, x86_64, 1 thread).
It is NOT the official result; the official numbers are in `../official_mac/`. No new experiment was run for this PR.

Compared 555 numeric summary.json leaves (timing/env excluded): 14 differ; max |diff| = 9.71e-15 at `.B_diag_matched_task0[1].B_hand_traj_norm_change`.
Summary values are stored rounded (3–4 decimals), so differences are float-order effects across platforms.
