# Saved factor models for Tern replay

These 25 `.npy` arrays are the `theta`, `gain`, and `threshold` entries from the five tasks × five seeds in `experiments/sparse_associative_memory/factorized_nway_energy_results/models` on branch `codex/sparse-associative-memory` (commit `9f9c76ac`). They are copied weights, not new fits. Tern's `load_tensor` in this checkout cannot read compressed `.npz`, so the entries were extracted with `unzip -p`.

For each `TASK_seedSEED.npz`, the extraction was:

```bash
mkdir -p examples/value_memory_prior_models/TASK_seedSEED
unzip -p TASK_seedSEED.npz theta.npy > examples/value_memory_prior_models/TASK_seedSEED/theta.npy
unzip -p TASK_seedSEED.npz gain.npy > examples/value_memory_prior_models/TASK_seedSEED/gain.npy
unzip -p TASK_seedSEED.npz threshold.npy > examples/value_memory_prior_models/TASK_seedSEED/threshold.npy
```

The [Tern replay](../learned_value_memory_fair.tern) loads these arrays and scores original test cues. No Python fitting or evaluation is performed.
