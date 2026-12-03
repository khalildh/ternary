# Delayed-query comparison

Complete 12-step trajectories on 384 odd-parity nuisance cases per seed. This split is held out from frozen-codec fitting, not from teacher or SR joint training. All six orders of three later read commands are included.

| Method / reset interval | Seed 0 | Seed 1 | Seed 2 | Pooled complete | Pooled read answers |
| --- | ---: | ---: | ---: | ---: | ---: |
| internal/0 | 384/384 | 384/384 | 384/384 | 1152/1152 | 3456/3456 |
| behavior/1 | 384/384 | 384/384 | 384/384 | 1152/1152 | 3456/3456 |
| behavior/2 | 384/384 | 384/384 | 384/384 | 1152/1152 | 3456/3456 |
| behavior/4 | 384/384 | 384/384 | 384/384 | 1152/1152 | 3456/3456 |
| qbi_binary/1 | 48/384 | 48/384 | 78/384 | 174/1152 | 1780/3456 |
| qbi_binary/2 | 96/384 | 62/384 | 48/384 | 206/1152 | 2086/3456 |
| qbi_binary/4 | 160/384 | 128/384 | 136/384 | 424/1152 | 2576/3456 |
| centroids/1 | 288/384 | 336/384 | 288/384 | 912/1152 | 3216/3456 |
| centroids/2 | 288/384 | 336/384 | 288/384 | 912/1152 | 3216/3456 |
| centroids/4 | 320/384 | 352/384 | 320/384 | 992/1152 | 3296/3456 |
| centroids32/1 | 384/384 | 384/384 | 384/384 | 1152/1152 | 3456/3456 |
| centroids32/2 | 384/384 | 384/384 | 384/384 | 1152/1152 | 3456/3456 |
| centroids32/4 | 384/384 | 384/384 | 384/384 | 1152/1152 | 3456/3456 |
| qbi_mlp/1 | 144/384 | 186/384 | 96/384 | 426/1152 | 2596/3456 |
| qbi_mlp/2 | 150/384 | 192/384 | 154/384 | 496/1152 | 2762/3456 |
| qbi_mlp/4 | 220/384 | 256/384 | 144/384 | 620/1152 | 2840/3456 |
| sr_soft/1 | 48/384 | 64/384 | 64/384 | 176/1152 | 1808/3456 |
| sr_soft/2 | 64/384 | 368/384 | 384/384 | 816/1152 | 2924/3456 |
| sr_soft/4 | 8/384 | 15/384 | 36/384 | 59/1152 | 2173/3456 |
| sr_hard/1 | 192/384 | 96/384 | 144/384 | 432/1152 | 2688/3456 |
| sr_hard/2 | 192/384 | 0/384 | 48/384 | 240/1152 | 2598/3456 |
| sr_hard/4 | 32/384 | 0/384 | 0/384 | 32/1152 | 1636/3456 |

The QBI variants are integer binary adaptations without optional distillation. `centroids` is an unsupervised control, not SR-RNN. `sr_soft` and `sr_hard` use the same jointly fine-tuned weights and centroids; soft mixtures have more than eight possible memory values. SR receives 2,000 extra task updates. These are not compute-matched reproductions of published benchmarks.

[Full protocol and limitations](../../delayed_query_reset.md). Raw records retain every seed, training histories, code occupancy, both evaluation splits and hashes. Checkpoint binaries stay local.
