# 128-node cycles, 1,000 transitions

Three seeds, 512 evaluation graphs per seed. Fresh 128-node single cycles; every intermediate prediction is checked. Models train from scratch for 2,000 updates (batch eight), with four-step trace supervision or the one-hop control. No further training occurs during long evaluation.

## Complete-trajectory accuracy (%)

| Feedback | Steps | Seed 0 | Seed 1 | Seed 2 | Pooled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Internal only | 1 | 100.00 | 100.00 | 100.00 | 100.00 |
| Internal only | 4 | 68.55 | 65.82 | 74.41 | 69.60 |
| Internal only | 12 | 0.00 | 0.00 | 0.00 | 0.00 |
| Internal only | 100 | 0.00 | 0.00 | 0.00 | 0.00 |
| Internal only | 1000 | 0.00 | 0.00 | 0.00 | 0.00 |
| Discrete only, same checkpoint | 1 | 100.00 | 100.00 | 100.00 | 100.00 |
| Discrete only, same checkpoint | 4 | 100.00 | 100.00 | 100.00 | 100.00 |
| Discrete only, same checkpoint | 12 | 100.00 | 100.00 | 100.00 | 100.00 |
| Discrete only, same checkpoint | 100 | 100.00 | 100.00 | 100.00 | 100.00 |
| Discrete only, same checkpoint | 1000 | 100.00 | 100.00 | 100.00 | 100.00 |
| Hybrid every 2 | 1 | 100.00 | 100.00 | 100.00 | 100.00 |
| Hybrid every 2 | 4 | 100.00 | 100.00 | 100.00 | 100.00 |
| Hybrid every 2 | 12 | 100.00 | 100.00 | 100.00 | 100.00 |
| Hybrid every 2 | 100 | 100.00 | 100.00 | 100.00 | 100.00 |
| Hybrid every 2 | 1000 | 100.00 | 100.00 | 100.00 | 100.00 |
| Hybrid every 4 | 1 | 100.00 | 100.00 | 100.00 | 100.00 |
| Hybrid every 4 | 4 | 68.55 | 65.82 | 74.41 | 69.60 |
| Hybrid every 4 | 12 | 33.59 | 28.91 | 34.96 | 32.49 |
| Hybrid every 4 | 100 | 0.00 | 0.00 | 0.00 | 0.00 |
| Hybrid every 4 | 1000 | 0.00 | 0.00 | 0.00 | 0.00 |
| Hybrid every 8 | 1 | 100.00 | 100.00 | 100.00 | 100.00 |
| Hybrid every 8 | 4 | 68.55 | 65.82 | 74.41 | 69.60 |
| Hybrid every 8 | 12 | 0.00 | 0.00 | 0.00 | 0.00 |
| Hybrid every 8 | 100 | 0.00 | 0.00 | 0.00 | 0.00 |
| Hybrid every 8 | 1000 | 0.00 | 0.00 | 0.00 | 0.00 |
| Discrete only, one-hop-trained | 1 | 100.00 | 100.00 | 100.00 | 100.00 |
| Discrete only, one-hop-trained | 4 | 100.00 | 100.00 | 100.00 | 100.00 |
| Discrete only, one-hop-trained | 12 | 100.00 | 100.00 | 100.00 | 100.00 |
| Discrete only, one-hop-trained | 100 | 100.00 | 100.00 | 100.00 | 100.00 |
| Discrete only, one-hop-trained | 1000 | 100.00 | 100.00 | 100.00 | 100.00 |

## Final-node accuracy at step 1,000 (%)

| Feedback | Seed 0 | Seed 1 | Seed 2 | Pooled |
| --- | ---: | ---: | ---: | ---: |
| Internal only | 1.56 | 0.39 | 0.20 | 0.72 |
| Discrete only, same checkpoint | 100.00 | 100.00 | 100.00 | 100.00 |
| Hybrid every 2 | 100.00 | 100.00 | 100.00 | 100.00 |
| Hybrid every 4 | 0.00 | 0.20 | 0.00 | 0.07 |
| Hybrid every 8 | 0.59 | 1.17 | 1.17 | 0.98 |
| Discrete only, one-hop-trained | 100.00 | 100.00 | 100.00 | 100.00 |

## Interpretation and controls

- This is retraining at 128 nodes, not transferring the 16-node checkpoint to unseen identities. Fixed one-hot source/destination encodings expand D from 32 to 256; triadic branch width remains 16. Total parameters increase from 13,920 to 369,408, with 90,368 learned parameters. Query/value routes, graph encodings and readout remain fixed.
- All feedback variants within a block-trained seed use identical weights and the trained Q16 residual scale 32768. The separately one-hop-trained model retains scale 65536. Correct target nodes are never fed back. The 1/4/12-step scores distinguish failure to learn short transitions from failure of long recurrence.
- A 128-node cycle contains 128 distinct transitions. A 1,000-step trajectory traverses it seven full times plus 104 steps. This is a larger structured lookup task, not a 1,000-distinct-node path or raw-text reasoning.
- For deterministic resets every 1/2/4/8 steps, 128 is a multiple of the reset interval. A completely correct first lap returns to the same predicted-node embedding and reset phase; later laps then repeat the same computation. The test executes all 1,000 updates, but these are not 1,000 independent decisions. Uninterrupted latent state need not return to the same vector after one lap.
- CPU matrices use int64 throughout. SciPy CSR products skip exact zeros; sparse versus dense integer training matches full optimizer state and gradients. Floating-point arithmetic is used only for reports and choosing which equivalent matrix-product implementation to execute.
- Inference caches unchanged memory K/V and executes the query row. Full reference logits match at all 13 test steps, every reset interval, both 16 and 128 nodes; each final checkpoint additionally matches all 12 steps at intervals 0/1/8 on eight cases. All 1,000 query updates are actually executed; no cycle extrapolation is used.
- Three seeds run concurrently on a shared Mac; timings in the raw files are not a controlled speed comparison. Checkpoint hashes, source hashes, training histories, per-step counts and first-error histograms are retained. Checkpoint binaries are local outputs.

## Reproduce

```sh
uv pip install --python .venv/bin/python --target build/step-loops-deps --no-deps scipy==1.17.1
export PYTHONPATH=build/step-loops-deps:. TERN_NO_GPU=1 TERN_DEVICE=cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q -n0 tests/test_large_graph_loops.py tests/test_step_loops.py \
  tests/test_hybrid_step_loops.py tests/test_looped_triadic_ffn.py
for seed in 0 1 2; do
  for variant in block onehop; do
    python -m triadic.large_graph_run --seed "$seed" --variant "$variant" \
      --out "build/step-loops-128/${variant}-s${seed}.json"
  done
done
python -m triadic.large_graph_report --runs build/step-loops-128 \
  --out docs/results/step_supervised_loops/nodes128
```
