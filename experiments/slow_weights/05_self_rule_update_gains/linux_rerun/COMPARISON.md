# Linux rerun vs official Mac run

Box: Linux x86-64 container, Python 3.11.18, NumPy 2.4.3, SciPy 1.17.1 (isolated venv), one BLAS thread, sequential, same `run.sh` and source.
The Mac run is authoritative; this rerun is a separate reproducibility check. Differences are reported, not explained (cause unestablished).

`out/results.json`: 1266 comparable leaves (timing/env leaves skipped: 26; present on one side only: 0); bit-identical: 889; differing: 377.

Numeric differences: 374; max abs 2.4e-14
Non-numeric differences (hashes/strings/flags): 3

Largest numeric differences:

| key | Mac | Linux | abs diff |
|---|---|---|---|
| `runs[1].fixed_rate_0.2.phase1_test_mse.50` | 4.14375 | 4.14375 | 2.4e-14 |
| `runs[0].fixed_rate_0.2.phase1_test_mse.100` | 1.10217 | 1.10217 | 5.55e-15 |
| `runs[1].meta.corr_logA_vs_log_inv_curvature_phase2` | 0.301818 | 0.301818 | 4.61e-15 |
| `runs[0].fixed_rate_0.2.phase1_test_mse.50` | 2.5168 | 2.5168 | 3.55e-15 |
| `runs[2].meta.corr_logA_vs_log_inv_curvature_phase2` | 0.554778 | 0.554778 | 2.22e-15 |
| `runs[0].transfer.learned_rule_frozen.test_mse.50` | 0.251645 | 0.251645 | 1.78e-15 |
| `runs[0].meta.corr_logA_vs_log_inv_curvature_phase1` | 0.786686 | 0.786686 | 1.67e-15 |
| `runs[1].meta.corr_logA_vs_log_inv_curvature_phase1` | 0.725386 | 0.725386 | 1.67e-15 |
| `runs[0].fixed_rate_0.2.phase2_test_mse.50` | 0.628498 | 0.628498 | 9.99e-16 |
| `runs[0].meta.phase2_test_mse.100` | 0.143926 | 0.143926 | 8.05e-16 |
| `runs[0].meta.phase2_test_mse.50` | 0.312899 | 0.312899 | 7.77e-16 |
| `runs[1].meta.phase2_test_mse.50` | 0.286083 | 0.286083 | 5.55e-16 |
| `runs[2].transfer.a0_rule.test_mse.50` | 0.683347 | 0.683347 | 5.55e-16 |
| `runs[2].transfer.fixed_rate_0.05.test_mse.50` | 0.683347 | 0.683347 | 5.55e-16 |
| `runs[2].transfer.learned_rule_frozen.test_mse.50` | 0.371432 | 0.371432 | 5.55e-16 |

Example non-numeric differences:

- `runs[0].meta.active_hash_end`: Mac `107c4fdcebb4cc078b59` vs Linux `24854d72b51aad082ea9`
- `runs[1].meta.active_hash_end`: Mac `c6c81fb1c91312392042` vs Linux `bc96313b43ec05690933`
- `runs[2].meta.active_hash_end`: Mac `98e957fc8415783c3f50` vs Linux `c50999593f72421d2e2a`

Linux tests: Ran 5 tests in 0.070s OK
