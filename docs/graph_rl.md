# Graph-composition RL on M5c

`tfs/graph_rl.py` trains the integer language policy to choose skill calls,
arguments, references and stopping. Compiled skill weights are immutable.
It starts from an existing checkpoint, generates attempts with that checkpoint,
checks the attempts, and updates the policy once before sampling the next group.
This is group-baseline REINFORCE with optional auxiliary cross-entropy, not
multi-epoch clipped GRPO. No learned reward model or teacher language model is
involved.

## Execution and objective

- The full integer hybrid decoder and trainer run through compiled tern programs
  on Metal (`--device gpu`). CPU is also supported.
- Calculator, sort/list operations, big arithmetic, VM, bind and echo execute from
  their exported circuit weights through `space/web/tool_nets.c` on CPU. This is
  the same C circuit executor used by the browser port. Python does orchestration,
  dataset generation and reward calculation. It does not substitute a tool oracle
  for an emitted circuit token. Every circuit output is additionally checked
  against the independent Python spec. A disagreement during a completion ends
  that attempt with zero reward, before emitting either disputed output. Its tape
  and `circuit_mismatch` details are retained; progress/evaluation summaries count
  these failures explicitly. They remain in the evaluation denominator. Prompt
  disagreements and executor errors still abort the run. This containment does
  not repair a defective circuit, and such failures must be investigated separately.
- Other skills, including the session filesystem, remain referenced in saved
  checkpoints. They are not exercised by this initial RL curriculum. Unsupported
  tool initiations and model-written reserved tokens fail the rollout.
- Each update combines several graphs (default four), each with G independently
  seeded attempts (default four) from the same policy snapshot. Reward baselines
  remain separate for each graph; a successful graph cannot borrow another graph's
  failures to obtain an advantage. Rollout execution is selected with
  `--rollout-mode sequential|prefix|trajectory|batched|combined` (details below).
  The reward is 1 for a correct answer, exactly the requested ordered calls, valid
  output and an explicit end token. Otherwise a valid attempt receives at most
  0.2 for its correct call prefix. Invalid attempts receive zero. Correct guesses
  without the requested calls cannot receive the terminal reward.
- Advantage is reward minus the group's mean, in Q16 (the rounding remainder is
  assigned to the last member so the advantages sum to zero). Constant-reward groups
  have zero RL gradient. They may still train on the auxiliary examples.
- The policy loss is `sum_i A_i sum_t CE_it / sum_i number_of_decisions_i`, with a
  **shared group denominator**. Identical action prefixes then cancel under the
  centered advantages, even when attempt lengths differ. `--normalization sequence`
  reproduces the initial experiment's per-attempt length normalization, which can
  give those common prefixes a nonzero gradient. Optional graph supervision
  and language replay each add their own mean CE, with default coefficients 0.05
  and 0.2. `--policy-weight 0` disables RL for the matched auxiliary-only control;
  zero auxiliary coefficients give pure RL.
- Prompts, forced skill outputs and padding positions have target -1 and weight
  zero. Forced results remain in context and can affect gradients of later
  decisions. The integer backward path scales **both** levels of the grouped
  output head's gradients by the signed Q16 weights.
  A very short failed attempt can have a large per-token weight beside long
  attempts. If needed, one positive factor scales the entire batch objective so
  every weight stays within ±64 Q16, keeping dlogits inside int32. This preserves
  direction and the policy/auxiliary ratio up to Q16 rounding; the factor is logged.
  That head bound does not guarantee that intermediate backward activations fit.
  The default `--gradient-divisor 16` reduces signed row weights during backward, then restores
  the factor in int64 gradient accumulators before averaging, clipping and the
  optimizer. It preserves the intended objective scale up to integer rounding.
  When enabled, a saturated activation/gain or weight-gradient backward pass is
  discarded and retried at twice the divisor before any optimizer update. The
  same inputs and rounding seeds are reused; accumulation buffers are cleared.
  Persistent saturation at 256 and restored matrix gradients outside int32 are
  rejected before updating. Divisors are powers of two from 1 to 256; 1 retains
  the original path. Rebuild the native
  trainer before a new run: a capability check rejects older binaries. Legacy
  runs without this setting must explicitly use `--gradient-divisor 1` to resume
  with their original numerical path.
  The runner requests `diagnostics=1`, stores `saturations.npy` per update and
  records activation/gain, forward-clamp and weight-gradient counts in progress.
  `backward_scale.npy` records actual divisor, retry count and the three discarded
  saturation counts. Only the final backward pass contributes to the update.
  These are distinct from the optimizer's `clips` counter.
- Training samples use temperature 1, top-k 0 and `raw_policy=1`. This disables
  inference's padding mask so the sampled distribution matches the integer CE
  distribution. Invalid tokens are failures, never silently rejected/resampled.
  Evaluation uses greedy selection under the same raw-policy contract. Its scores
  are not directly interchangeable with deployment's masked-sampler scores.
- A batch holds separate conversation rows, padded only to that batch's longest
  sequence. There is no 8K padding, no concatenation of unrelated conversations,
  and no truncation of teacher examples. `--microbatch` conversation rows run on
  the GPU at a time; int64 gradient accumulators remain on the device. Their mean
  feeds one optimizer update after all microbatches. The grouped head's stale
  gradients, row flags and norm statistics are cleared/rebuilt for accumulation.
  The first RL update resets optimizer state by default; `--initial-optimizer
  preserve` keeps the starting checkpoint's state. Subsequent updates retain it.
  The tied embedding retains its trit update. Both modes inherit its reference
  learning rate from `E.tset.txt` (then the saved schedule, then `--lr` as a
  fallback). Resetting moments does not rebase that reference to the new rate.
  `--trit-peak` explicitly overrides it. The learning rate and reference rate use
  Q32; the signed loss coefficients use Q16.

  This distinction matters for continued training: M5c's saved reference is
  67109. At `--lr 8389`, preserving it scales the embedding's eta/gamma to about
  one eighth of their peak values. Rebasing it to 8389 instead leaves them at
  full strength, even though the other matrices use the smaller learning rate.

`examples/hybrid_int_train.tern policy_step STATE BATCH OUT` consumes `tok.npy`,
`tgt.npy` and signed Q16 `weights.npy`, all B×T int64 arrays. It evaluates the entire
batch at one snapshot and makes one update. `update=0` writes gradients for parity
tests. `microbatch=M` divides B rows into M-row forward/backward passes, then averages
their gradients before that update (M must divide B). The output retains the original context configuration, tokenizer, grouped
head map, RoPE, query quantization, attention windows, action metadata and circuit
references. Adapters and code gates are explicitly unsupported by this mode.

### Training from verified partial executions

`--prefix-curriculum 0.5` starts half of eligible multi-call training groups at
a verified completed-call boundary in the graph's teacher trace. At least one
call remains. Other groups still start from the original question. A separate
seeded RNG chooses the boundaries without changing language-replay selection.
The circuits replay the supplied prefix, and the native model samples its own
continuation. The original end token remains the stop token after extending the
context.

All supplied tokens are context with zero direct loss. They earn no partial
reward; only correct calls in the generated continuation do. Training traces
record `provided_calls`/`provided_tokens`, and progress distinguishes
`scaffolded_groups` and `unscaffolded_successes`. The aggregate training success
count therefore includes continuation tasks and is not full-task accuracy.
Development and final evaluation always use original prompts without prefixes.

### Resident trainer and checkpoints

The default `--trainer-mode resident` starts `policy_serve` once and retains
model parameters and optimizer state across updates. It rebuilds the activation
workspace for each batch's length. It pulls optimizer row statistics before
releasing that workspace, so changing sequence length does not reset the rule.
`--trainer-mode process` preserves the process-per-update reference path.

Intermediate updates write inference weights for the rollout decoder, omitting
momentum and optimizer accumulators. They contain `inference_only.txt` and are
explicitly rejected as training restart points. Full checkpoints are written
every `--checkpoint-every` updates (default four) and at the final update.
No earlier artifacts are deleted. After interruption, `--resume` restarts at the
last full checkpoint and regenerates any later updates with the original seeds
and replay positions. A final batch with zero gradient still saves the resident
state, without applying an optimizer step or weight decay.

The default `--decoder-mode process` releases the decoder between updates.
Opt-in `--decoder-mode resident` retains it for batched and combined rollouts.
After an update it loads the new snapshot into the existing inference buffers, refreshes packed/half weight representations and invalidates
every KV history and output-head permutation. Pooled row-count contexts and
immutable RoPE tables survive. Tokenizer, tool, grouping and attention metadata
must remain identical; the host rejects a mismatch before sending a reload.
Checkpoints are immutable snapshots in distinct directories. Residency is
experimental: lower reload costs did not consistently improve total training
time on the measured 24 GB Mac. Rebuild the decoder for the reload protocol.

The batched decoder allocates inference-only parameters/workspaces, retaining no
matrix gradient, momentum or master buffers. Reload reads each int16 master
temporarily and converts it directly into the existing int8 weights on Metal;
the same kernel checks that packed ternary embeddings remain ternary. Packed
weights are regenerated, and the shared half-weight cache is marked stale.
The CPU path uses the corresponding integer conversion. The tensor loader skips
range scans only when the stored and requested integer dtypes are identical;
narrowing and other dtype conversions keep their validation.

`--rollout-prefill 64` limits the batched decoder's prefill workspace capacity.
It does not limit the conversation or training sequence length: longer prefixes
are processed in multiple chunks with the same attention history. This avoids
retaining workspaces sized for long generic-generation prefills while the
trainer runs. The value is configurable for workloads with longer prefixes.

Trainer residency and rollout batching are separate options; neither moves
circuit execution onto the GPU. `progress.json` records decoder startup/reload,
rollout, batch-write, trainer startup, and train/save wall times. `train.log`
records native setup, compute, and save times (the save interval also includes
the optimizer's post-dispatch work). `reload_costs` separates file reads,
parameter replacement, conversion and packing; prefix allocation/copy timers
measure the extra costs of sharing decoder histories.
See [resident decoder measurements](results/graph_rl/resident_decoder.md).

### Development checks during longer runs

`--eval-every 32 --checkpoint-every 16` evaluates the run's `test.json` panel and
language validation every 32 updates, between optimizer steps. The interval must
be a positive multiple of the full-checkpoint interval; zero disables it.
`eval_NNNN.json`, `eval_NNNN_language.log` and `eval_NNNN_summary.json` record each
check. The final update uses the existing final evaluation. No evaluation changes
optimizer state. Cumulative wall time includes intervening development checks;
the per-update phase timers still describe training work only.

Treat a panel inspected during training as development data. Reserve a separate
final set before training, select a checkpoint using only development metrics,
and then score that checkpoint and its starting model on the reserved set.

### Rollout batching and reusable state

GPU batched requests enclose prefill, optional prefix copying and sampling in one
outer command batch, preserving kernel order while avoiding intermediate CPU
waits. Outputs are read after synchronization. `BatchedRunner(..., fused=False)`
retains the unfused reference for profiling and tests.

The default `--rollout-mode batched` decodes the attempts for one graph together. Model
weights are shared. Attention caches have separate rows, and each attempt owns
its own compiled-circuit context and Python specification checker. The C contexts
share immutable exported weights, while their wires, attention history, error
flags, and pending forced outputs are private. Context selection on the host is
serialized; it is not a thread-safe API.

The sampler uses each attempt's original seed and position. Group and token
draws use PRNG elements 0 and 1, just as separate one-row runs do. Simply using
the ordinary batched sampler's row index would change those streams. Sampling
is skipped for finished lanes and lanes receiving forced outputs. When every
live lane is receiving forced tokens, those tokens are accumulated and prefilled
together at the next model decision. Finished lanes receive decoder padding;
that padding is never returned in a rollout or used as a training target.

Attempts remain synchronized by token position. Unequal lengths can waste
decoder work in finished lanes; different graph prompts are processed in
separate groups. The native protocol supports 1–32 rows and grouped heads; the
GPU path additionally requires the existing matrix-vector decoder's supported
dimensions. This is actual multi-row decoding, not multiple competing model
processes on the same GPU.

`--rollout-mode prefix` keeps generation sequential but reuses the prompt cache
for repeated attempts on the same graph. It truncates to the end of the shared
prefix and re-feeds the last prompt token with the new attempt's seed. Changed
prompts and new model snapshots invalidate reuse. Circuit state is reset and
replayed for each attempt. This avoids most repeated prompt encoding, but short
prompts may save too little work to produce a consistent wall-time improvement.
`--rollout-mode sequential` retains the reset-and-prefill reference path.

`--rollout-mode trajectory` extends sequential reuse to the previously decoded
continuation. It caches the small normalized inputs to the grouped output head
at model-decision positions, alongside the existing KV cache. If the complete
input prefix matches, it restores those head inputs and samples again with the
current attempt's seed. The first differing input invalidates the cached tail;
changed prompts and new model weights also invalidate reuse. This is a cache of
the previous path, not a tree retaining every explored branch.

The trajectory mode supports one-token, unsteered, raw-policy grouped GPU
sampling. It does not reuse the chosen action or reward. Without the separate
skill cache below, every attempt runs its compiled circuits independently;
specification checks always remain independent.
Changed tool outputs therefore invalidate reuse like any other differing token.
`reused_prefix_tokens` counts prompt positions skipped by the host;
`reused_trajectory_tokens` counts additional supplied positions whose model
encoding was skipped by the native cache. The counters do not overlap.

`--rollout-mode combined` batches attempts while computing their identical common
token history once. Logical attempts map to one computed decoder row. The grouped
output head samples independently with each logical attempt's original seed and
position. At the first divergence, a GPU kernel copies the shared KV prefix into
the full batch's separate rows, and decoding continues through the ordinary
batched path. This avoids intermediate two/three-row contexts and repeated
prefix copies. Later equal tokens never merge previously diverged histories.
The switch can occur inside a multi-token prefill. Each new graph resets
history ownership; each updated model snapshot invalidates all histories.
`shared_input_positions` counts avoided row-position computations relative to
the padded batch, `computed_input_positions` counts work actually performed,
and `prefix_branches` counts switches to a full batch (at most one per graph).

The implementation retains one single-row context and one full-batch context.
Weights and immutable RoPE tables are shared, but each context has private KV and
working buffers. The earlier tree of intermediate row counts remains accessible
through native `batch_share=1` for parity tests; the runner selects the single
switch with `batch_share=2`. This saves computation at an added memory cost and
can lose time to copying/allocation when batches diverge early.
It is an opt-in experiment; ordinary batching remains the default.

### Reusing compiled pure-skill transitions

`--skill-cache-mb 32` enables a bounded C transition cache, independently of the
decoder mode. The default is zero (disabled). Calculator, sort, big-integer,
bounded-VM and reference-binding nets are eligible, as is ordinary result echo.
Port-enabled echo is excluded because a held result can depend on external
state. No filesystem, actor, network or other external effect is coalesced.

Matching uses the exact immutable weight-blob identity/net index, context limit,
absolute position, current token's actual circuit feature vector, and **every
previous key/value byte in that net's attention heads**. This includes the
representation of the operation, resolved arguments and relevant prior state.
Reference resolution retains private state for each attempt. Its computation
can be copied only when its input features and full prior K/V agree; identical
call syntax with different referenced values is insufficient. Two transformer histories can share a skill
transition if these circuit inputs/state match; matching tool names or literal
arguments alone is insufficient. The lookup hash only selects a candidate:
feature and full KV equality are checked before accepting a hit.

Live lanes first compare against the preceding lane’s actual completed state.
When the position, features and all prior K/V bytes match, they copy its result
directly, avoiding a snapshot allocation. Prompt tokens are fed across lanes
one position at a time to enable this path. Reset invalidates the source position;
detach and destruction remove non-owning source pointers. Batched lanes
recompute on a mismatch without constructing a snapshot: snapshot allocation
and prefix copies erased the savings in measured training runs. Sequential
attempts retain the bounded snapshot cache. The byte option enables both paths;
batched execution does not add snapshots, though earlier sequential evaluations
may have populated the cache.

A hit restores the computed wires, fire/code output and new attention-cache row
into the consumer's own context. Arbitration still runs independently, as do
the Python specification checks. Scratch arrays are excluded because the native
executor initializes them before reading them. Errors are never cached.
This is reuse of executed compiled weights, not a substitution of Python answers.
The native attention kernel also skips exactly zero integer probabilities,
short-circuits the existing exponent cutoff, and reads contributing value rows
contiguously. Nonzero contributions retain their original order and rounding;
this introduces no attention threshold or approximation.
It is conservative transition reuse, not general symbolic memoization across
different positions or arbitrary semantically equivalent sessions.

The byte limit bounds stored entries; peak native cache memory also includes
metadata and one temporary entry (at most half the configured limit).
`skill_reuse` logs hits/misses/bypasses, the `live_hits` subset, and stored/peak cache bytes;
`circuit_seconds` measures native circuit execution, including cache lookup/copy.
All circuit calls are serialized, and contexts hold the shared cache alive.
See [combined reuse measurements](results/graph_rl/combined_reuse.md) for exactness,
end-to-end timing, and memory limitations on full M5c.

### Profiling reuse

`python -m tfs.profile_graph_reuse --step STEP --data DATA/train.json --decoder BIN
--out RESULTS` alternates modes graph by graph inside one resident decoder.
Every mode occupies every order position across four rounds. It checks exact
rollout tapes and reports decoder/request, native per-tool execution, comparison
and copy times. `batch_profile=1` enables diagnostic reset-time mode switches;
ordinary execution leaves these timers disabled. With fused dispatch, feed and
sampling phase times measure enqueue/final synchronization, not separate GPU
kernel execution. This isolates algorithm overhead; full training runs still
measure startup, memory residency, gradients and saving separately.
See [profiled reuse fixes](results/graph_rl/reuse_profile.md).

## Data and evaluation

The generator uses `tfs/graphs.py`'s executable graph oracles and verified teacher
tapes. The initial curriculum uses calc/sort/big/vm and 1–4-node graphs. The
held-out set has disjoint graph shapes, phrasing sets and operand keys. Pass earlier
pretraining `keys.json` files with `--exclude` to exclude their operand keys too;
this does not establish exclusion from every historical corpus. The `train.json`
and `test.json` files are frozen before rollout sampling. Neither test teachers
nor test outcomes enter a training batch.

Language replay respects a corpus's existing token loss mask. Replay and language
validation require matching base token IDs. The language check uses fixed held-out
windows and reports CE before and after; a rise of at most 0.03 nats is the local
retention gate. This small panel is not a replacement for the archived full
assistant and language suites. No checkpoint is automatically promoted.

## Running

Compile `examples/hybrid_int_gen.tern` and `examples/hybrid_int_train.tern` using
`tern.compiler.build`, including this revision's `raw_policy` and `policy_step`
options. Then, from the repository root:

```sh
python -m tfs.graph_rl prepare --step "$M5C_STEP" --out "$DATA_DIR" \
  --train 128 --test 24 --lengths 1,2,3,4 --exclude "$M5C_GRAPH_KEYS"
python -m tfs.graph_rl run --step "$M5C_STEP" --data "$DATA_DIR" \
  --out "$RUN_DIR" --decoder "$DECODER" --trainer "$TRAINER" \
  --updates 16 --graphs-per-update 4 --group 4 --microbatch 2 --budget 384 \
  --replay "$LANGUAGE_TRAIN" --language-valid "$LANGUAGE_VALID"
```

Run the control from the **same starting checkpoint**, same data and seed, in a
different output directory with `--policy-weight 0`. Each run preserves its
configuration, sampled token tapes and written/forced flags, per-attempt rewards,
integer training batches, checkpoints, baseline/final cases and language losses.
`progress.json` distinguishes batches with an RL gradient from auxiliary-only
updates. `result.json` records final results without selecting a checkpoint using
the test set.
An interrupted run can resume with identical arguments plus `--resume`, retaining
the last full checkpoint, baseline, replay RNG position and iteration seeds.

## Validation

`tests/test_graph_rl.py` checks target alignment and forced-token masking, the
degenerate-group and auxiliary-control cases, reward requirements, and exact
CPU/Metal gradient and optimizer-state agreement with the independent integer
reference, including accumulation and a resumed trit update. Both flat and grouped
output heads are covered. Resident training is compared with process-per-update
training across changing sequence lengths, including inference snapshots and
checkpoint-only exports. Full M5c runs additionally
check compiled circuit/spec agreement on every consumed token.

Results from the completed local experiments are recorded in
[the experiment report](results/graph_rl/report.md). A small before/after change alone cannot
establish that RL improved generalization; compare the auxiliary-only control and
report the sample count.

The [pipeline optimization report](results/graph_rl/pipeline_optimization.md)
records resident/process timing comparisons and exact checkpoint parity.
The [rollout optimization report](results/graph_rl/rollout_optimization.md)
compares sequential, prompt-prefix, trajectory-cache, and batched execution.

### Continuing without reheating the checkpoint

If `--lr` is omitted, the runner asks the native trainer for the saved checkpoint's
learning rate using its WSD schedule and step number. It does not substitute the
schedule peak. If that metadata is unavailable, an explicit rate is required.
Resume retains the recorded run rate. For original M5c step 5860 the native
schedule reports 1677 Q32; the earlier 8389 continuation was five times higher.
The separate `--trit-peak` reference still follows the rules above.

### Retaining original tool use

Language replay alone does not explicitly rehearse established tool decisions.
`python -m tfs.graph_retention --step STEP --source CORPUS/train.bin --out FILE`
selects complete original documents and their existing masks. Repeat `--source`
to mix corpora. It checks every used token ID against the checkpoint (including
the corpus's binding-aware tokenizer where available), excludes partial and
oversized documents without truncating them, and records source hashes/offsets.
It never constructs new targets for forced outputs.

Pass `--retention FILE --retention-weight 0.5` to append one original document
per graph group, alongside graph-teacher and language replay rows. Documents have
independent context. The selection is deterministic by seed and graph index,
independent of rollout and language-replay random streams. Checkpoint tokenizer
and tool hashes are required; resume checks the retention-file hash. An explicit
retention file with weight zero keeps identical auxiliary rows, padding and
microbatch layout for a matched control, while giving those rows zero loss.

`--monitor CASES` adds a development panel that may share training graph
structures, but must have disjoint prompts and tracked operand keys. It is scored
before training, at development checkpoints, and after training; it never supplies
gradients. The original `test.json` remains the distinct-structure/wording panel.
Larger evaluations restart the native decoder every 64 cases, retaining case
order, greedy sampling and global seeds.

### Repeated dependent chain families

`python -m tfs.graph_curriculum --step STEP --out DIR --development OOD_CASES`
uses the existing fuzzer to select dependent two-, three- and four-call
structures. Every call after the first reads the preceding result. It resamples
constants while preserving operations/references, then uses the existing graph
oracle and skill specifications to verify every intermediate result and teacher
trace. Templates are balanced by length and first tool (calc, sort, big, VM).

Each family has separate training, development and reserved final constant
assignments, tracked operand keys and exact prompts. The family development set
uses accepted wording and the same structures; the separate OOD panel tests
unfamiliar structures/wording. These answer different questions and must be
reported separately. Original-corpus exclusions can be supplied with repeated
`--exclude`. All settings, family structures and file hashes are saved.

Optional `--latest-result` lowers an immediate scalar dependency to the compiled
binder's existing `<|arg_rk|>` reference. For example, call three consuming call
two's first value can use `<|arg_r1|>` instead of `<|arg_c2_1|>`. References to
older calls retain their explicit indices. This changes teacher decisions, not
prompts, requested computations, resolved calls, forced outputs or the reward
criterion. It excludes ask/literal source nodes and requires clean traces without
injected error recovery. Indexed references remain the default. Test both forms
through the actual compiled circuits before using a lowered corpus; improved
learning must be established by a matched training comparison.

For a bounded family curriculum, `--train-budget 256` can shorten sampled
training attempts while keeping the normal evaluation `--budget 384`. An
explicit training budget is rejected if it cannot fit any complete verified
teacher trace. It does not shorten teacher documents or alter evaluation budgets.
The default zero retains the existing shared-budget behavior.

For coordinated GPU use, `--updates 128 --stop-after 32` releases the native
processes after the full update-32 checkpoint and any scheduled development
checks. It records `stop_0032.json`, not a completed `result.json`. Resume with
`--resume --stop-after 64` (or zero to finish). This execution limit may change
on resume; training parameters and data may not. The stop must coincide with a
full optimizer checkpoint. Stateless tool replay and the existing replay-RNG
restoration preserve the resumed batch sequence.
