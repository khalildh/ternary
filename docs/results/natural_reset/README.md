# Learned-representation comparison

384 fresh stream histories/memory combinations per seed; 12 outputs must all be correct. No hidden-state noise, rotations or selective scaling. Clustering capacity equals the number of discovered behavior classes within each seed.

| Method | Reset | Seed 0 | Seed 1 | Seed 2 | Pooled complete | Pooled memory answers | Pooled stream answers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Internal | — | 384/384 | 384/384 | 384/384 | 1152/1152 | 3456/3456 | 10368/10368 |
| behavior | 1 | 384/384 | 384/384 | 384/384 | 1152/1152 | 3456/3456 | 10368/10368 |
| behavior | 2 | 384/384 | 384/384 | 384/384 | 1152/1152 | 3456/3456 | 10368/10368 |
| behavior | 4 | 384/384 | 377/384 | 384/384 | 1145/1152 | 3449/3456 | 10368/10368 |
| raw_sse | 1 | 384/384 | 384/384 | 384/384 | 1152/1152 | 3456/3456 | 10368/10368 |
| raw_sse | 2 | 384/384 | 384/384 | 384/384 | 1152/1152 | 3456/3456 | 10368/10368 |
| raw_sse | 4 | 384/384 | 384/384 | 384/384 | 1152/1152 | 3456/3456 | 10368/10368 |
| raw_validation | 1 | 384/384 | 384/384 | 384/384 | 1152/1152 | 3456/3456 | 10368/10368 |
| raw_validation | 2 | 384/384 | 384/384 | 384/384 | 1152/1152 | 3456/3456 | 10368/10368 |
| raw_validation | 4 | 384/384 | 384/384 | 384/384 | 1152/1152 | 3456/3456 | 10368/10368 |
| standard_sse | 1 | 49/384 | 166/384 | 207/384 | 422/1152 | 2439/3456 | 10368/10368 |
| standard_sse | 2 | 94/384 | 182/384 | 301/384 | 577/1152 | 2714/3456 | 10368/10368 |
| standard_sse | 4 | 152/384 | 259/384 | 314/384 | 725/1152 | 2972/3456 | 10368/10368 |
| standard_validation | 1 | 139/384 | 229/384 | 245/384 | 613/1152 | 2725/3456 | 10368/10368 |
| standard_validation | 2 | 147/384 | 185/384 | 304/384 | 636/1152 | 2811/3456 | 10368/10368 |
| standard_validation | 4 | 183/384 | 275/384 | 318/384 | 776/1152 | 3020/3456 | 10368/10368 |
| whiten_sse | 1 | 144/384 | 192/384 | 171/384 | 507/1152 | 2684/3456 | 10368/10368 |
| whiten_sse | 2 | 139/384 | 233/384 | 261/384 | 633/1152 | 2876/3456 | 10368/10368 |
| whiten_sse | 4 | 199/384 | 250/384 | 301/384 | 750/1152 | 3039/3456 | 10368/10368 |
| whiten_validation | 1 | 157/384 | 192/384 | 159/384 | 508/1152 | 2705/3456 | 10368/10368 |
| whiten_validation | 2 | 168/384 | 233/384 | 261/384 | 662/1152 | 2907/3456 | 10368/10368 |
| whiten_validation | 4 | 221/384 | 250/384 | 295/384 | 766/1152 | 3046/3456 | 10368/10368 |

## Fitting

- Seed 0: 8 behavior classes; encoder attempts `[{"quadratic": false, "epochs": 1, "wrong": 0}]`.
- Seed 1: 8 behavior classes; encoder attempts `[{"quadratic": false, "epochs": 1, "wrong": 0}]`.
- Seed 2: 8 behavior classes; encoder attempts `[{"quadratic": false, "epochs": 1, "wrong": 0}]`.

## Learned geometry at step 2

| Seed | Median memory-flip squared distance | Median stream-history-change squared distance | Within-history squared variation | Between-memory squared variation |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 5695 | 311 | 25919 | 484416 |
| 1 | 4431 | 202 | 15348 | 417008 |
| 2 | 9045 | 807 | 57685 | 786304 |

Geometry measurements are descriptive, not causal attribution. All five sampled phases and paired-distance distributions are retained. [Protocol and interpretation](../../natural_reset.md).
