# Frozen latent/discrete recurrence driving actor tool chains

| Calls | Internal only | Discrete every step | Hybrid every 2 |
|---|---:|---:|---:|
| 2 | 190/192 | 192/192 | 192/192 |
| 4 | 20/192 | 192/192 | 192/192 |
| 5 | 0/192 | 192/192 | 192/192 |
| 7 | 0/192 | 192/192 | 192/192 |
| 8 | 0/192 | 192/192 | 192/192 |
| 12 | 0/192 | 192/192 | 192/192 |
| 16 | 0/192 | 192/192 | 192/192 |

Complete ordered calls, exact skill events, final filesystem, answer and halt.
Three frozen transition seeds share one frozen learned child decoder; same cases and layouts.
No retraining or correct intermediate-node/result feedback.
See [protocol and limits](../../latent_actor_chains.md).
