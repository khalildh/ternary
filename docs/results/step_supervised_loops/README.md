# Recorded integer transition-loop experiment

[Protocol, architecture and limitations](../../step_supervised_loops.md). All three seeds are included. Values are mean ± sample standard deviation, not confidence intervals.

The [100- and 1,000-step follow-up](long_execution/README.md) extends the same
checkpoints and includes internal-only, hybrid, and both discrete-only controls.

## Held-out node accuracy (%)

| Condition | 1 hop | 2 hops | 4 hops | 8 hops | 12 hops |
| --- | ---: | ---: | ---: | ---: | ---: |
| ffn-final | 0.39 ± 0.68 | 3.71 ± 2.06 | 6.97 ± 1.14 | 6.12 ± 1.11 | 6.38 ± 0.45 |
| ffn-trace | 100.00 ± 0.00 | 4.17 ± 0.98 | 4.88 ± 0.90 | 6.51 ± 1.00 | 6.71 ± 1.11 |
| block-final | 0.07 ± 0.11 | 1.76 ± 3.04 | 5.40 ± 2.55 | 6.38 ± 1.18 | 5.79 ± 0.41 |
| block-trace | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| wide-ffn-trace | 100.00 ± 0.00 | 6.58 ± 1.30 | 6.45 ± 1.03 | 6.18 ± 0.30 | 7.29 ± 0.45 |
| onehop-trace | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 |

The one-hop control is trained on one transition and uses its own discrete prediction as the next query. Other rows train for four iterations. All conditions use the same structured memory and fixed query/value routes; this is not raw-text reasoning.

## Removing attention after iteration one

| block-trace seed | Original 4-hop accuracy | Ablated 4-hop accuracy | Original 12-hop accuracy | Ablated 12-hop accuracy |
| --- | ---: | ---: | ---: | ---: |
| 0 | 100.00% | 4.10% | 100.00% | 6.84% |
| 1 | 100.00% | 1.56% | 100.00% | 1.17% |
| 2 | 100.00% | 0.20% | 100.00% | 1.17% |

## Same-checkpoint hybrid at 50 transitions

Each row scores 512 cases. The graph is a 16-node cycle; these are 50 successive transitions, not 50 distinct nodes. Every intermediate step is scored. Resets use predicted nodes only, inside one recurrent forward, with unchanged weights and residual scale.

| Seed | Reset every (0 = never) | Correct final node | Entire trajectory correct |
| --- | ---: | ---: | ---: |
| 0 | 0 | 66/512 | 37/512 |
| 0 | 1 | 512/512 | 512/512 |
| 0 | 2 | 512/512 | 512/512 |
| 0 | 4 | 512/512 | 512/512 |
| 0 | 8 | 512/512 | 512/512 |
| 1 | 0 | 396/512 | 385/512 |
| 1 | 1 | 512/512 | 512/512 |
| 1 | 2 | 512/512 | 512/512 |
| 1 | 4 | 512/512 | 512/512 |
| 1 | 8 | 512/512 | 512/512 |
| 2 | 0 | 174/512 | 158/512 |
| 2 | 1 | 512/512 | 512/512 |
| 2 | 2 | 512/512 | 512/512 |
| 2 | 4 | 512/512 | 512/512 |
| 2 | 8 | 512/512 | 512/512 |

The internal and independently implemented chunked versions match all recorded per-step correct counts, complete-trajectory counts and first-error histograms for all 15 conditions. Unit tests additionally compare predictions directly and alter labels to check non-leakage.

The separate one-hop-trained control also has 512/512 completely correct 50-step trajectories in each of its three seeds with discrete feedback (`onehop50.json`).

## CPU cost and parameter counts

| Condition | Total parameters | Learned parameters | Matrix MACs/token | Training seconds | Forward batch ms | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ffn-final | 13920 | 9504 | 42048 | 81.99 ± 34.00 | 8.58 ± 0.26 | 57.69 ± 15.18 |
| ffn-trace | 13920 | 9504 | 42048 | 66.08 ± 6.18 | 8.47 ± 0.74 | 65.73 ± 2.08 |
| block-final | 13920 | 9504 | 57600 | 92.41 ± 3.58 | 13.89 ± 1.18 | 71.53 ± 1.49 |
| block-trace | 13920 | 9504 | 57600 | 93.53 ± 5.25 | 12.20 ± 1.12 | 72.38 ± 0.44 |
| wide-ffn-trace | 17472 | 13056 | 56256 | 73.01 ± 5.98 | 10.78 ± 2.08 | 70.00 ± 1.11 |
| onehop-trace | 13920 | 9504 | 14400 | 28.15 ± 2.03 | 3.74 ± 0.21 | 54.60 ± 1.29 |

Timings are Python/NumPy integer reference measurements on a shared Mac, not compiled-kernel benchmarks. The wider FFN approximately matches matrix compute, not wall time. Raw JSON records all individual scores, trajectories, histories, hashes, counters, timings and platform metadata. Model checkpoints are reproducible local outputs and are not committed.

The completed larger-graph follow-up is in [nodes128/README.md](nodes128/README.md).
The learned reset follow-up is documented in [../../learned_reset.md](../../learned_reset.md).
