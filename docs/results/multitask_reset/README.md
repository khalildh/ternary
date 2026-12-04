# Shared codec: three-seed results

Complete eight-step trajectories on 48 held-out corridor combinations per seed. The teacher saw all combinations; only codec fitting held these initial combinations out.

| Mode | Seed 0 | Seed 1 | Seed 2 | Pooled |
| --- | ---: | ---: | ---: | ---: |
| internal | 48/48 | 48/48 | 48/48 | 144/144 |
| reset1 | 46/48 | 46/48 | 48/48 | 140/144 |
| reset2 | 48/48 | 48/48 | 48/48 | 144/144 |
| reset4 | 48/48 | 48/48 | 48/48 | 144/144 |
| constant | 30/48 | 30/48 | 30/48 | 90/144 |
| node_only | 24/48 | 24/48 | 24/48 | 72/144 |

## Held-out task breakdown, pooled across seeds

| Mode | Color | Shape | XOR | Joint |
| --- | ---: | ---: | ---: | ---: |
| internal | 36/36 | 36/36 | 36/36 | 36/36 |
| reset1 | 36/36 | 36/36 | 36/36 | 32/36 |
| reset2 | 36/36 | 36/36 | 36/36 | 36/36 |
| reset4 | 36/36 | 36/36 | 36/36 | 36/36 |
| constant | 24/36 | 24/36 | 24/36 | 18/36 |
| node_only | 24/36 | 18/36 | 18/36 | 12/36 |

## Encoder fitting

- Seed 0: classes per node [3, 4, 4, 4, 4, 4, 1, 1, 1, 1]; attempts `[{"quadratic": false, "epochs": 2000, "wrong": 66, "examples": 2160}, {"quadratic": true, "epochs": 146, "wrong": 0, "examples": 2160}]`.
- Seed 1: classes per node [3, 4, 4, 4, 4, 4, 1, 1, 1, 1]; attempts `[{"quadratic": false, "epochs": 2000, "wrong": 73, "examples": 2160}, {"quadratic": true, "epochs": 265, "wrong": 0, "examples": 2160}]`.
- Seed 2: classes per node [3, 4, 4, 4, 4, 4, 1, 1, 1, 1]; attempts `[{"quadratic": false, "epochs": 2000, "wrong": 36, "examples": 2160}, {"quadratic": true, "epochs": 137, "wrong": 0, "examples": 2160}]`.

[Protocol and limitations](../../multitask_reset.md). Raw JSON includes training histories, both split scores, task breakdowns, split membership and source/state hashes. Manifest records local checkpoint hashes; checkpoint binaries are not committed.
