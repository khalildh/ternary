# Frozen actor models on longer call chains

The [variable-length multi-skill follow-up](actor_graph_curriculum.md) now trains
both architectures on graph-fuzzer chains with filesystem and VM operations.
It improves trained-length execution, but neither model succeeds at held-out
lengths in that matched-budget experiment.

This follow-up evaluates the two completed checkpoints from
[shared actor training](shared_actor_training.md), without training or edits to
their learned parameters. It asks whether the learned two-call behavior extends
to 4, 8 and 16 dependent calls.

## Free-generation results

Each cell is complete-chain successes / 64 requests. Inline and token-delivery
conditions have identical complete-chain scores, shown separately for clarity.

| Requested calls | Shared inline | Control inline | Shared token | Control token |
|---|---:|---:|---:|---:|
| 2 (positive control) | 64/64 | 64/64 | 64/64 | 64/64 |
| 4 | 0/64 | 0/64 | 0/64 | 0/64 |
| 8 | 0/64 | 0/64 | 0/64 | 0/64 |
| 16 | 0/64 | 0/64 | 0/64 | 0/64 |

Exact execution and final-answer correctness are also zero on every longer
condition. Every longer episode has an absent or incorrect first child request,
including its operands and/or raw-versus-final codebook selection. Thus the
failure is already present before a sequence of correct dependent calls; this
does not demonstrate gradual state degradation over a long successful prefix.

The control generates exactly two children on all four- and eight-call requests
and halts; at 16 calls it generates two children in 54 cases and three in 10
per mode. Shared halts in 26/64 four-call and 57/64 eight-call cases per mode.
On every 16-call request, shared generates **zero completed child invocations**
and reaches the 512-token budget without halting. Neither implementation raised
an execution error, and all audited attention remained within owner permissions.

For example, the first four-call request means `2 + 0 THEN 1 THEN 2 THEN 2`,
with codebook B used only for the final result. The required first child is
`BOOK_RAW 2 + 0`. Shared instead requests `BOOK_B 0 + 0`; control requests
`BOOK_B 2 + 2`. These are caller-policy errors, not failures of the addition
circuit.

### Curriculum limitation

The models were trained with `actor_mid_data.py`, whose chain family always has
two calls. This experiment **did not train them with the repository's broader
variable-length graph fuzzer**. `graphs.py` supports variable graph lengths and
`graph_curriculum.py` accepts dependent-family lengths; the current general
training-graph bound there is 10, with a separate 12-node OOD probe. Those
generators are not automatically connected to this 85-token actor toy's protocol.

Insufficient curriculum coverage is therefore a leading explanation, not an
isolated causal finding. This test simultaneously changes request syntax,
positions and chain length. It establishes that the current frozen checkpoints
do not generalize to this extension, **not** that shared recurrence cannot
execute longer chains. A stronger learning test should materialize verified
variable-length graphs in this actor protocol, balance lengths and stopping
points, and hold out graph structures and lengths separately. No such training
was performed in this frozen-checkpoint experiment.

## Protocol

- 64 requests at each length (2, 4, 8, 16), each in inline and token delivery,
  for each model: 1,024 freely generated episodes in total.
- The two-call group is the same 64 held-out requests used previously. Its
  prompts and canonical traces are byte-for-byte unchanged.
- Longer prompts extend `CHAIN BOOK a + b THEN c` by repeating `THEN operand`.
  Every intermediate child must publish its raw numeric result; only the last
  child uses the requested output codebook. The next child must use the previous
  result as its first operand. No new token IDs are introduced.
- Longer cases are selected deterministically (seed 62017), before inference.
  Every constituent arithmetic pair occurs in the training data, every running
  total is at most 15, and increments are 0, 1 or 2. At least one quarter of the
  increments are nonzero. This avoids out-of-range arithmetic as the reason for
  failure. Requests are unique within each length.
- Success requires the entire ordered sequence of child requests, all expected
  skill events/results, the final answer and halting. Final-answer correctness
  and exact execution are also recorded separately. Ending early with a
  coincidentally correct value does not pass.
- Inference cache and token budget are 512. Canonical 16-call traces need 360
  positions inline and 376 with token delivery, leaving substantial room. The
  actor controller is unchanged: its depth limit constrains nested actors, not
  the total number of sequential children. These chains stay at depth one.
- RoPE tables are extended using the existing integer formula, with no position
  scaling. The first two two-call requests in both modes are checked at the old
  and enlarged capacities; tokens and per-token records must match exactly.

This is **not a pure recurrent-depth test**. Longer requests also introduce an
untrained prompt length and repeated-`THEN` syntax, and extend the root actor's
local context beyond the training sequence length of 40. A failure does not
isolate recurrent state stability from parsing or positional generalization.
The number of internal attention/FFN iterations remains four per token.

## Infrastructure controls

For each model and delivery mode, the first request at each length is also
freely generated in the compiled recurrent graph and compared exactly with its
integer reference, including tokens, logit hashes, residuals, actor registers
and caches. The clock/phase wiring is rebuilt for capacity 512; learned weights
and actor-control rules are unchanged.

Separately, one **supplied** 16-call trace per model and mode checks that the
compiled controller, skill and cache can execute all 16 children and return the
right answer. These traces are infrastructure controls, not model-generated
successes, and never enter free-generation inputs.

**All controls passed:** 16 free-run compiled/reference comparisons, four
supplied 16-call infrastructure traces, and eight old/new-capacity comparisons.
Both model hashes match the previously published trained checkpoint hashes and
remain unchanged after evaluation. **Four CPU unit tests passed.**

Raw [cases](results/actor_long_chains/cases.json), per-model
[shared report](results/actor_long_chains/shared/report.json) and
[control report](results/actor_long_chains/control/report.json), and compressed
episode records are in `docs/results/actor_long_chains/`.

All model arithmetic is integer on CPU. Checkpoint file hashes are checked
before and after evaluation. The four unit tests in
`tests/test_actor_long_chains.py` cover the unchanged two-call protocol, arithmetic
support, correct dependent requests and rejection of lucky early answers.

Reproduce with the existing trained checkpoint (no training command):

```sh
TERN_DEVICE=cpu TERN_NO_GPU=1 PYTHONPATH=. python -m tfs.actor_long_chains \
  --checkpoint build/shared-actor-training/shared-s0/step_06000 \
  --data build/shared-actor/data --out build/actor-long-chains/shared --shared 1
```

For the control, use `four-layer-s0/step_06000`, a separate output directory and
`--shared 0`. The default is 64 cases per length; `--count` permits smaller
diagnostic runs.
