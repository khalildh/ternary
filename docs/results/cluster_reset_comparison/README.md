# Stronger eight-state clustering

All methods use eight states. Complete held-out-codec trajectories pooled across three seeds (1,152 cases per interval). Selection occurs before odd-parity evaluation.

| Method | Reset 1 | Reset 2 | Reset 4 |
| --- | ---: | ---: | ---: |
| behavior | 1152/1152 | 1152/1152 | 1152/1152 |
| original_centroids8 | 912/1152 | 912/1152 | 992/1152 |
| lloyd_raw_sse | 1152/1152 | 1152/1152 | 1152/1152 |
| lloyd_raw_validation | 1152/1152 | 1152/1152 | 1152/1152 |
| lloyd_scaled_sse | 216/1152 | 358/1152 | 462/1152 |
| lloyd_scaled_validation | 258/1152 | 408/1152 | 508/1152 |
| emeans_raw_sse | 1152/1152 | 1152/1152 | 1152/1152 |
| emeans_raw_validation | 1152/1152 | 1152/1152 | 1152/1152 |
| emeans_scaled_sse | 194/1152 | 326/1152 | 453/1152 |
| emeans_scaled_validation | 216/1152 | 419/1152 | 500/1152 |
| lloyd_raw_sse_linear | 1152/1152 | 1152/1152 | 1152/1152 |
| emeans_raw_sse_linear | 1152/1152 | 1152/1152 | 1152/1152 |

## CPU and memory measurements

Rows show each seed separately to expose timing variation. Codec timings are medians of 11 interleaved rounds, each averaging 100 calls. Full-loop timings are medians of seven interleaved executions of 384 twelve-step trajectories with resets every two steps. Codec array bytes exclude Python objects and the common model; traced peaks include temporary allocations for one batch-384 codec call, not whole-process RSS.

| Codec | Seed | Array bytes | Peak traced bytes | Batch 1 µs | Batch 384 µs | Full loop ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| behavior | 0 | 2688 | 157944 | 8.29 | 74.15 | 43.52 |
| behavior | 1 | 2688 | 157944 | 11.54 | 74.66 | 48.29 |
| behavior | 2 | 2688 | 157944 | 10.04 | 114.25 | 72.01 |
| lloyd_raw_sse_linear | 0 | 2688 | 157944 | 7.38 | 68.43 | 43.71 |
| lloyd_raw_sse_linear | 1 | 2688 | 157944 | 10.03 | 68.37 | 47.36 |
| lloyd_raw_sse_linear | 2 | 2688 | 157944 | 8.96 | 107.88 | 68.24 |
| emeans_raw_sse_linear | 0 | 2688 | 157944 | 7.45 | 68.73 | 42.99 |
| emeans_raw_sse_linear | 1 | 2688 | 157944 | 10.11 | 68.47 | 43.77 |
| emeans_raw_sse_linear | 2 | 2688 | 157944 | 9.03 | 107.81 | 68.96 |

## Search cost

Clustering times include all 16 restarts and their task-validation executions, even though the SSE-selected winner does not use task validation. Behavior fitting includes teacher probes and classifier fitting. These are actual workflow costs, not matched optimization budgets.

| Seed | Behavior fit ms | Raw Lloyd search + validation ms | Raw e-means search + validation ms |
| --- | ---: | ---: | ---: |
| 0 | 16.86 | 470.81 | 654.23 |
| 1 | 16.21 | 475.21 | 662.48 |
| 2 | 15.94 | 470.92 | 726.33 |

[Protocol, e-means adaptation and interpretation](../../cluster_reset_comparison.md). Raw records retain every candidate, both selection rules, failed standardized variants, exact source/checkpoint hashes and every timing round.
