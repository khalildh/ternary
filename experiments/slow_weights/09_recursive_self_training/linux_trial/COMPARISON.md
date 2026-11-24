# Linux box trial vs official Mac run (recursive_self_training)

The Linux run is a **pre-official box trial** of byte-identical code and trained/*.json (Python 3.11.18, numpy 2.4.3, scipy 1.17.1, x86_64, 1 thread).
It is NOT the official result; the official numbers are in `../official_mac/`. No new experiment was run for this PR.

Compared 893 numeric summary.json leaves (timing/env excluded): 45 differ; max |diff| = 0.001 at `.conditions.ood_rotation.randU_rec.auc[mean,sd][0]`.
Summary values are stored rounded (3–4 decimals), so differences are float-order effects across platforms.
