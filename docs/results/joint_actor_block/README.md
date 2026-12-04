# Jointly trained recurrent actor block

| Calls | Discrete: complete | Hybrid: complete | Discrete: requests | Hybrid: requests |
|---|---:|---:|---:|---:|
| 2 | 130/192 | 130/192 | 192/192 | 192/192 |
| 4 | 134/192 | 134/192 | 192/192 | 191/192 |
| 5 | 131/192 | 129/192 | 192/192 | 192/192 |
| 7 | 140/192 | 138/192 | 192/192 | 191/192 |
| 8 | 133/192 | 132/192 | 191/192 | 189/192 |
| 12 | 130/192 | 124/192 | 191/192 | 183/192 |
| 16 | 133/192 | 122/192 | 188/192 | 176/192 |

Each denominator is 64 programs repeated across three independently trained seeds.
Complete success includes the final encoded answer, filesystem and halt.
Both feedback modes use the same final weights for each seed.

See [architecture, training, limitations and reproduction](../../joint_actor_block.md).
The archive includes all 5,376 raw/normalized episodes, six complete training histories,
development probes, checkpoint/data/source hashes, and the 30-test CPU validation log.
