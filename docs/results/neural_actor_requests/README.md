# Neural instruction reads and request generation

| Calls | Discrete every step | Hybrid every 2 |
|---|---:|---:|
| 2 | 192/192 | 192/192 |
| 4 | 192/192 | 192/192 |
| 5 | 192/192 | 192/192 |
| 7 | 192/192 | 192/192 |
| 8 | 192/192 | 192/192 |
| 12 | 192/192 | 192/192 |
| 16 | 192/192 | 192/192 |

Each denominator repeats 64 cases across three frozen transition seeds.
One trained request decoder and one frozen child decoder are shared across conditions.
See [protocol, failed first trial, and controls](../../neural_actor_requests.md).
