# Long-execution follow-up: 100 and 1,000 transitions

Same saved checkpoints, no retraining, integer CPU execution. Each condition uses the same 512 graph/query cases in each of three seeds. Every intermediate prediction is checked. The 100-step correct-count vectors match the first 100 steps of the 1,000-step runs.

The block-trace checkpoint was trained on four steps. Internal-only never resets; discrete-only resets every step; hybrids reset every 2/4/8 steps inside a single recurrent forward. The separately trained one-hop control feeds back its own prediction between calls. Residual scales remain as trained (Q16 32768 and 65536 respectively).

## Entire trajectory correct (cases out of 512)

| Depth | Condition | Seed 0 | Seed 1 | Seed 2 |
| ---: | --- | ---: | ---: | ---: |
| 100 | Internal only | 0 | 103 | 30 |
| 100 | Discrete only, same checkpoint | 512 | 512 | 512 |
| 100 | Hybrid, reset every 2 | 512 | 512 | 512 |
| 100 | Hybrid, reset every 4 | 512 | 512 | 512 |
| 100 | Hybrid, reset every 8 | 512 | 512 | 512 |
| 100 | Discrete only, one-hop-trained | 512 | 512 | 512 |
| 1000 | Internal only | 0 | 3 | 0 |
| 1000 | Discrete only, same checkpoint | 512 | 512 | 512 |
| 1000 | Hybrid, reset every 2 | 512 | 512 | 512 |
| 1000 | Hybrid, reset every 4 | 512 | 512 | 512 |
| 1000 | Hybrid, reset every 8 | 512 | 512 | 512 |
| 1000 | Discrete only, one-hop-trained | 512 | 512 | 512 |

## Final-node accuracy (%)

| Depth | Condition | Seed 0 | Seed 1 | Seed 2 |
| ---: | --- | ---: | ---: | ---: |
| 100 | Internal only | 5.27 | 22.66 | 12.11 |
| 100 | Discrete only, same checkpoint | 100.00 | 100.00 | 100.00 |
| 100 | Hybrid, reset every 2 | 100.00 | 100.00 | 100.00 |
| 100 | Hybrid, reset every 4 | 100.00 | 100.00 | 100.00 |
| 100 | Hybrid, reset every 8 | 100.00 | 100.00 | 100.00 |
| 100 | Discrete only, one-hop-trained | 100.00 | 100.00 | 100.00 |
| 1000 | Internal only | 5.47 | 7.03 | 5.66 |
| 1000 | Discrete only, same checkpoint | 100.00 | 100.00 | 100.00 |
| 1000 | Hybrid, reset every 2 | 100.00 | 100.00 | 100.00 |
| 1000 | Hybrid, reset every 4 | 100.00 | 100.00 | 100.00 |
| 1000 | Hybrid, reset every 8 | 100.00 | 100.00 | 100.00 |
| 1000 | Discrete only, one-hop-trained | 100.00 | 100.00 | 100.00 |

## Scope and reproduction

These are repeated traversals of 16-node cycles, not 100 or 1,000 distinct nodes. Fixed graph encodings/query/value routes remain in place. The result measures execution stability in this structured task; it does not establish arbitrary-depth reasoning or an advantage over discrete-only feedback. Resets use predicted nodes, never targets, through explicit integer argmax/embedding lookup in the executor.

Seeds ran in three concurrent CPU processes. Recorded elapsed times include contention and are not a speed benchmark. No GPU or additional training was used. Checkpoint hashes match the original training records. Raw files preserve every per-step correct count and first-error histogram.

```sh
for depth in 100 1000; do
  for seed in 0 1 2; do
    TERN_NO_GPU=1 TERN_DEVICE=cpu python -m triadic.hybrid_step_loops \
      --checkpoints build/step-loops-main --out "build/step-loops-long/block-s${seed}-d${depth}.json" \
      --depth "$depth" --seeds "$seed"
    TERN_NO_GPU=1 TERN_DEVICE=cpu python -m triadic.hybrid_step_loops \
      --checkpoints build/step-loops-main --out "build/step-loops-long/onehop-s${seed}-d${depth}.json" \
      --depth "$depth" --seeds "$seed" --pattern onehop-trace --intervals 1 --execution chunked
  done
done
python -m triadic.long_loop_report --runs build/step-loops-long \
  --training build/step-loops-main --out docs/results/step_supervised_loops/long_execution
```
