# Shared recurrent transition with compiled actors

The bounded actor toy can now execute the **same attention + triadic FFN
parameters four times** inside a token forward pass. Its compiled actor control,
private attention masks, cache writes, skill circuit and clock are retained.
`compile_graph(..., shared_layer=0)` exports one parameter bank instead of
selecting among four distinct banks. The default four-bank compiler is unchanged.

```
compiled token / actor decision
  -> embed token
  -> shared attention + triadic FFN, iteration cache 0
  -> shared attention + triadic FFN, iteration cache 1
  -> compiled addition skill injects its result when permitted
  -> shared attention + triadic FFN, iteration cache 2
  -> shared attention + triadic FFN, iteration cache 3
  -> readout and compiled actor commit
  -> next token
```

Each iteration reads memory again using the updated residual. The explicit actor
registers, ownership, local positions, token memory, pending results, phase and
four K/V banks keep the existing state ABI. Weight sharing does **not** alias
the K/V banks. No codec, clustering, hidden-state reset or replacement of actor
registers is involved. The skill changes the residual after iteration two; its
effect reaches the following attention computation.

The serialized graph runs through the existing generic integer tensor executor.
Compiled circuits still decide scheduling, token priority, actor transitions,
visibility, skill permission and stopping. The host supplies storage and calls
the graph repeatedly. This change does not newly lower the graph to scalar
ReGLU gates or remove the generic numerical executor.

## Validation scope

This is an **architecture integration and exactness experiment**, not a new
training result. Parameters are initialized directly with integer RNG draws.
The oracle is the old unrolled decoder with all layer parameters tied to the
same bank, including scales and normalization gains. It is not the original
trained four-layer model: changing that model's weights to shared weights
would not preserve its learned policy automatically.

The probe compares five actor families (leaf, nested, chain, siblings, depth
refusal), three skill modes (inline, token, zero), and two execution conditions:
supplied complete traces and prompt-only free decoding. Supplied traces test
compiled control paths; free decoding checks numerical equivalence and does
not establish successful learned tool use. Comparisons include tokens, owners,
positions, actor registers, per-token logit hashes, per-block residuals, events,
final K/V caches and forbidden attention.

Regression tests additionally check mid-skill snapshot/resume, one cache bank
and address updated per iteration, absorbing halt, result intervention, skill
effects on the next attention iteration, and execution after host decoder,
actor, skill and argmax callbacks are replaced with failing stubs. Raw fixed
ticks must agree with the observational runner.

All model arithmetic is CPU integer. The probe disables reference floating
BLAS shortcuts and guards matrix operands; timing/reporting uses ordinary
wall-clock numbers. No GPU is used.

## Results

**30/30 comparisons matched exactly**, with zero forbidden attention in all
cases. **16 CPU tests passed**, including the new integration tests and the
original recurrent-actor suite. The skill intervention changed the next
iteration's K/V computation while leaving actor registers and caches unchanged
at the injection boundary. Saved state resumed exactly after live skill calls.

| Export | Four distinct banks | One shared bank |
|---|---:|---:|
| Tensor graph nodes | 606 | 586 |
| Constant array bytes | 4,920,536 | 3,080,024 |
| Recurrent state bytes | 195,600 | 195,600 |
| Median seconds, 313 ticks | 1.379 | 1.245 |

Constants shrink **37.4%**, including unchanged actor/skill circuit constants.
State names, shapes, dtypes and initial values are identical. Timings are three
local CPU samples per variant on the same supplied chain trace, with no other
test from this experiment running concurrently. They are illustrative wall
times on a shared machine, not a reliable speedup claim or learned accuracy
comparison. The four-bank timing control retains its distinct random weights;
the exactness oracle instead ties those weights to match the shared variant.

Raw cases, final-state hashes, integer matmul count and timing samples:
[report.json](results/shared_actor_transition/report.json).

Reproduce:

```sh
TERN_DEVICE=cpu TERN_NO_GPU=1 PYTHONPATH=. python -m tfs.shared_actor --out build/shared-actor
TERN_DEVICE=cpu TERN_NO_GPU=1 PYTHONPATH=. python -m pytest -q -n0 tests/test_shared_actor.py
```

Run `tests/test_recurrent_actor.py` alongside the new tests for the 16-test
regression check.

The [completed training follow-up](shared_actor_training.md) now trains this
tied transition with gradients summed across iterations, using supervised
actor/tool token trajectories, and compares held-out free-running chains with
the four-layer control. Auxiliary supervision at each internal iteration is
not part of that comparison. The execution tests here remain distinct from
those learning results.
