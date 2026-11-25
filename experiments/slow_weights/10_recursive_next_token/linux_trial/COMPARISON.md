# Linux box trial vs official Mac run (recursive_next_token)

The Linux run is a **pre-official box trial** of byte-identical code and trained/*.json (Python 3.11.18, numpy 2.4.3, scipy 1.17.1, x86_64, 1 thread).
It is NOT the official result; the official numbers are in `../official_mac/`. No new experiment was run for this PR.

Compared 787 numeric summary.json leaves (timing/env excluded): 28 differ; max |diff| = 1.55e-09 at `.conditions.austen_test.stream.phi_drift_ext_carry_max`.
Summary values are stored rounded (3–4 decimals), so differences are float-order effects across platforms.
