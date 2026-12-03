# Internal refinement before actor requests

| Iterations | Discrete complete | Hybrid complete | Discrete requests | Hybrid requests |
|---|---:|---:|---:|---:|
| 1 | 218/448 | 205/448 | 435/448 | 414/448 |
| 2 | 168/448 | 126/448 | 376/448 | 264/448 |
| 4 | 190/448 | 111/448 | 398/448 | 246/448 |

One common initialization, three 1,000-update continuations. Each condition uses
64 programs at seven lengths. This is not a multi-seed or compute-matched comparison.

See [architecture, training and limitations](../../thinking_actor_block.md).
The archive contains all 2,688 episodes and internal-state hashes, three training histories,
before/after and truncated-loop probes, source/checkpoint hashes, and CPU test results.
