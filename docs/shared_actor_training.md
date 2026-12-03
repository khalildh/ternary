# Training the shared transition with compiled actors

**The shared transition learned the bounded actor/tool chains.** Both models
generated all 64 dependent two-call chains correctly in both delivery modes,
including exact calls, arguments, publications and stopping. Sharing performed
better on sibling calls and on the aggregate held-out suite in this seed.

The [frozen longer-chain follow-up](actor_long_chains.md) tests these same
checkpoints at 4, 8 and 16 calls. Neither generalizes successfully to that
untrained request extension; the curriculum and context-length limitations
are documented separately there.

This is a matched, single-seed CPU integer training comparison of the shared
transition from `shared_actor_transition.md` and the original four-distinct-layer
actor architecture. Both are trained afresh. The control is the original
architecture and data recipe, not a reuse of its historical trained checkpoint.

## Completed results

Each cell is correct public answer **and** halt / total requests. Evaluation
supplies only the root request, without teacher call traces or teacher answers.
The model generates calls; the compiled skill supplies their computed results.

| Family | Four-layer inline | Shared inline | Four-layer token | Shared token |
|---|---:|---:|---:|---:|
| Leaf | 71/72 | 71/72 | 72/72 | 72/72 |
| Delegate | 71/72 | 71/72 | 72/72 | 72/72 |
| Nested delegation | 71/72 | 71/72 | 72/72 | 72/72 |
| Depth-limit refusal | 72/72 | 72/72 | 72/72 | 72/72 |
| Dependent two-call chain | 64/64 | 64/64 | 64/64 | 64/64 |
| Sibling calls | 28/72 | **70/72** | 29/72 | **72/72** |
| **All in-range** | **377/424** | **419/424** | **381/424** | **424/424** |
| Out-of-range nested | 7/60 | 16/60 | 5/60 | 16/60 |

Exact execution matches the answer-success counts for every in-range family.
On out-of-range requests, exact traces are 6/60 and 4/60 for control inline/token,
and 15/60 in both shared modes. A correct final answer sometimes occurred
despite a noncanonical trace. Out-of-range generalization remains poor.

Both models follow the changed first-child result in **64/64 interventions**,
including passing the changed operand into the second child. Removing the
inline skill projection reduces nested/chain success to **4/64** for each model.
This supports actual use of the returned skill result, rather than success
solely from memorized arithmetic.

All **30 compiled-graph comparisons per model** match their decoder references
exactly, including two counterfactual chains per model. These are parity checks,
not 30 successful tasks: compiled executions also reproduce model failures.
All audited runs have zero forbidden attention.

| Training measure | Four-layer control | Shared transition |
|---|---:|---:|
| Independent master-weight/gain entries (excluding representation scales) | 315,136 | 87,040 |
| Updates | 6,000 | 6,000 |
| Supervised tokens | 965,818 | 965,818 |
| Final minibatch loss | 0.00133464 | 0.00006527 |
| Native training elapsed seconds | 1,695.87 | 1,669.89 |

Training ran concurrently on the same Mac, two CPU threads per process; the
elapsed times are not a controlled speed comparison. Integer loss uses an
approximate logarithm and may be slightly negative near zero; raw logs retain
those values. Final minibatch loss is not held-out accuracy.

### What failed

All five shared in-range inline failures involve the same leaf request:
13 + 15 in codebook A. The skill correctly computes and delivers 28, but the
learned readout emits token 58 instead of 73. This error propagates through
delegation and through two sibling cases. Token delivery succeeds on all of
these cases.

The control has an additional argument-generation failure on sibling requests:
the first skill's sum differs from the requested first sum in 43/72 cases in
each mode (0/72 for shared). For example, when asked to run 12 + 0 and 2 + 15,
it requests **12 + 5** from the first child, producing 17 instead of 12. The
shared model requests 12 + 0 correctly. The circuit computes what it was asked
to compute; the learned caller supplied the wrong argument. This is an observed
behavioral failure, not a localization to a particular attention head.

This establishes learned tool/actor use in the shared architecture and an
advantage on this particular comparison. It does not establish a general
advantage of weight sharing: there is only one seed, one task family and one
training recipe. The historical four-layer run used a different initialization
and reached 424/424 in-range; this new integer-initialized control is not that
checkpoint. Replication across seeds is needed before attributing the gap
reliably to the architecture.

Raw [summary](results/shared_actor_training/summary.json),
[failure example](results/shared_actor_training/failure-analysis.json), and
per-model reports, compressed episode records, traces, hashes and training logs
are in `docs/results/shared_actor_training/`.

## Protocol

- Vocabulary 85, width 128, four attention/triadic iterations, four heads, F=8,
  KVQ=4. Shared: one attention/FFN bank reused four times, including its gains
  and scales. Control: four independently trainable banks.
- Seed 0, integer initialization, 6,000 updates, batch 16, sequence length 40,
  peak learning rate 12,884,902 in Q32, 600-update warmup, existing integer
  schedule and SRM optimizer. No gain weight decay or extra warmup curriculum.
- Same sampled rows in the same order: eight logical conversations per update,
  each paired as inline and token delivery. Two of eight draws come from the
  leaf subset, matching the established actor recipe.
- Dataset: existing actor-mid generator. Prompt tokens, forced copies and forced
  numeric result tokens are masked out of loss. Learned targets include calls,
  arguments, publications, return and stopping. Training uses actor-local
  teacher-forced histories; inference receives only the root request.
- The input-only frozen skill produces per-position training shifts after block
  two. In inference the circuit computes the result live. Actor registers,
  ownership masks, positions and per-iteration K/V banks are not trained or reset.
- Shared gradients from all four unrolled uses are summed in int64, saturated
  once to the existing gradient bound, then clipped and applied to **one**
  optimizer bank. Each layer keeps a distinct gradient buffer. Updated weights
  are broadcast for the next unrolled pass. They are not independently optimized
  or averaged after updates. Shared weights are exported once in the compiled
  recurrent graph; the checkpoint repeats them for compatibility with the
  established decoder/evaluator.

This trains next-token decisions along actor/tool trajectories. It does not add
auxiliary prediction heads at each internal iteration or train a new actor
scheduler. Both conditions use the same supervision.

## Verification and evaluation

Native first-step gradients, updated parameters, scales, momentum, optimizer
normalizers and counters match an independent integer Python reference exactly
for both variants, through two consecutive updates. The shared checkpoint's repeated layers also match each
other after the update. Tests: `tests/test_shared_actor_training.py`.

**20 CPU tests passed** across `test_shared_actor_training.py`,
`test_shared_actor.py` and `test_recurrent_actor.py` (91.62 seconds), including
the four new native-training parity tests and the existing actor integration
and regression checks.

The complete established held-out suite checks free generation in inline and
token modes, including nested calls, siblings, dependent chains, depth refusal
and out-of-range requests. Success requires the correct public answer **and**
halting. Exact execution compares the whole generated trace with its reference.
Changed-result interventions test whether the first child's changed answer
becomes the second child's operand. Zeroed inline skill ports test dependence
on the skill rather than arithmetic memorization.

The complete suite uses the established audited integer decoder with compiled
actor circuits. Separately, the first two cases of **every** held-out family,
in both delivery modes, are freely generated by the compiled recurrent graph
and compared with that decoder, including every block residual, logit hash,
actor register and final cache. Cases are selected before seeing results.
One changed-result chain per delivery mode is additionally compared in each
compiled model.

No GPU is used. Native training, initialization, backpropagation and optimizer
arithmetic are integer; evaluation disables the reference floating BLAS
shortcuts. Loss display and elapsed-time reporting use floating-point numbers.

Reproduce each condition in a fresh output directory:

```sh
TERN_DEVICE=cpu TERN_NO_GPU=1 PYTHONPATH=. python -m tfs.shared_actor_training train \
  --data build/shared-actor/data --out build/actor-train-control --shared 0 --steps 6000
TERN_DEVICE=cpu TERN_NO_GPU=1 PYTHONPATH=. python -m tfs.shared_actor_training train \
  --data build/shared-actor/data --out build/actor-train-shared --shared 1 --steps 6000
TERN_DEVICE=cpu TERN_NO_GPU=1 PYTHONPATH=. python -m tfs.shared_actor_training evaluate \
  --data build/shared-actor/data --out build/actor-eval-shared --shared 1 \
  --checkpoint build/actor-train-shared/run/step_06000
```

Use `--shared 0` and the control checkpoint/output paths for control evaluation.
This remains a bounded toy with one arithmetic skill, at most two child actors
and depth two. One seed cannot establish a general architecture advantage;
held-out root requests need not contain unseen constituent child questions.
