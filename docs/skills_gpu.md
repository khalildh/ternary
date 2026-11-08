# Native integer execution of compiled skill weights

Status: the generic graph engine runs on Metal. Full merged-model/actor integration,
virtual paging, eviction and composed masking are still being implemented.

Grouped-head/trit-embedding vocabulary preparation now supports the real checkpoint
shape. New groups keep the old member count, old E/group rows stay exact, and unused
tail IDs are explicit padding. This prepares training/export artifacts; the current
reference merged decoder refuses grouped heads until group-aware composition exists.
Applying a flat E-logit bump to the hierarchical sampler would be incorrect.

`tfs/native.py` serializes existing exported skill graphs into one versioned int64
tensor. Python is offline export glue: it materializes the existing feature callbacks
into tables. `examples/skill_runtime.tern` executes the resulting artifact using Tern
GPU kernels. No Python skill function or MLX operation participates in execution.

The artifact contains constants, token and position feature weights, sparse trit
left/gate forms, head forms, value/output wire maps, and explicit controller input
and output maps. Large coefficients currently present in attention projections are
lifted into constant-cell ReGLUs; graph coefficients remain -1,0,+1. Mutable wire
values and attention caches are separate from the artifact.

Each depth executes attention heads then ReGLUs, matching `tfs/net.py`. Attention
uses the integer exponential, Q15 probabilities, the reference rounding and int32
saturation. Equal scores are averaged through integer softmax; the engine does not
replace attention with argmax. Powers-of-four head widths and their specified query
scales allow the score's scale factors to cancel exactly, avoiding an oversized
temporary while preserving the reference score.

The first native test uses the actual exported calculator circuit on
`99999999 * 99999999`, including its forced decimal answer. Every original wire at
every token is compared with the NumPy circuit reference. A separate tie test
distinguishes integer softmax from an argmax shortcut. These verify graph execution;
they do not establish a trained policy or full-checkpoint integration.

```sh
uv run pytest -q -n0 tests/test_tfs_native.py
uv run python -m tfs.native RUN/step_N build/native_skills --capacity 1024
uv run python -m tern.compiler examples/skill_run.tern -o build/skill_run
TERN_DEVICE=gpu TERN_GPU_LOG=1 build/skill_run graph.npy tokens.npy output.npy
```

`skill_run` optionally accepts a fourth input matrix for explicitly mapped input
wires. The actor controller can use the same artifact representation, with no token
feature table. Actor state feedback and decoder dispatch must stay on device when
that integration lands; the standalone driver currently supplies each input row.

The engine retains current wire values and head K/V caches, not every wire's full
history. Debug exports can expose all original wires through the output map.
The first implementation favors exactness over optimized launch counts.
