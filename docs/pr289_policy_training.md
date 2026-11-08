# Full next6 policy training with verified task graphs

This experiment fine-tunes the actual D768, 12-layer next6 checkpoint using
[PR289](https://github.com/khalildh/ternary/pull/289)'s calculator/sort task graphs.
The model and optimizer run in native Tern on Metal. Fixed compiled skill weights
are not updated. Their forced response tokens have zero training loss; calls and
final answers are supervised.

The decoder architecture is the existing composite transformer/skill system.
This does not train the separate mid-layer attention graft or claim learned actor
coordination. All 22 skill components and the actor vocabulary/schema are retained;
the workflow dataset trains calculator and sorting policy only.

## Data and split boundaries

`tfs.task_fuzz_training` preserves the final V=178605 tokenizer and full-toolset
source-isolated oracle. Every accepted document is independently checked against
the exported calculator/sort circuits and compiled composition force/routing
outputs. Passive-component control tokens, unexpected forces, and incompatible
grammar masks reject the document. Passive circuits are not individually replayed;
the manifests state that boundary explicitly. Delegated event witnesses never
become token SFT.

The immutable `verified_250k` corpus contains:

| split | distinct documents | tokens | supervised tokens | graph families |
|---|---:|---:|---:|---:|
| train |3982|298833|91488|33|
| valid |197|17266|4741|3|
| test |199|16713|5193|8|

Family hashes preserve PR289's topology/operation/reference split policy. There
are no shared families between splits. The initial generator assigns
`sort.sort` followed by counting to test and `sort.rev` followed by counting to
train: this stratum includes an unseen output opcode, not merely a new composition.
Interpret those failures accordingly.

Language replay is extracted from the already validated native corpus's original
language spans, retaining token IDs, masks and tokenizer hashes. The training
mixture is 90% workflow tokens and 10% language tokens; this is a sampling share,
not a claim that 90% of supervised targets are workflow tokens.

## Training configuration

Run outputs are under the main checkout, not this worktree:

```
build/fuzzer_policy_training/verified_250k/
build/fuzzer_policy_training/language_replay/
build/fuzzer_policy_training/capped_run/
runs/pr289-policy-next6-20261108-capped/
```

The capped run starts from
`build/skills_native_next6/all_prepared/step_03973`, preserving the source optimizer
and trit-embedding update state. It processes 2097152 tokens with batch 4, sequence 512,
learning rate 268435 in Q32, WSD warmup 32768 tokens and final decay 262144 tokens.
Checkpoints and resume state are written every 65536 tokens. The source checkpoint
and datasets remain unchanged.

With those prepared inputs available, use a new output directory:

```sh
python -m tern.compiler examples/hybrid_int_train.tern -o build/fuzzer_policy_training/hybrid_int_train
TERN_DEVICE=gpu TERN_THREADS=4 TERN_GC_MAX_MB=2048 TERN_GC_GROWTH=2 \
  build/fuzzer_policy_training/hybrid_int_train train runs/pr289-policy-reproduction \
  from=build/skills_native_next6/all_prepared/step_03973 from_opt=1 etrit=1 \
  data=build/fuzzer_policy_training/verified_250k/sft \
  sources=build/fuzzer_policy_training/verified_250k/sft:90,build/fuzzer_policy_training/language_replay:10 \
  val_sources=1 batch=4 seq=512 tokens=2097152 ckpt_every=32 eval_tokens=2048 \
  lr=268435 sched=wsd warmup_tokens=32768 decay_tokens=262144 \
  layer_recompute=1 seed=20261108 resume_dir=1
```

The run wrapper additionally monitors system free memory and stops below the
repository's 25% floor; do not run another heavy process alongside training.

The environment is `TERN_DEVICE=gpu TERN_THREADS=4 TERN_GC_MAX_MB=2048
TERN_GC_GROWTH=2`, with `layer_recompute=1`. A monitor stops the owned process group
below 25% free system memory. The exact command, executable hash, source/data hashes,
environment, memory samples and execution result are in `capped_run/`.

An earlier uncapped run hit the memory floor before its first checkpoint. Its
partial logs are preserved separately and no unsaved updates are attributed to the
capped run. The capped run's early logged losses match the original run exactly.

Every saved checkpoint retains padding and tool/actor metadata. Tokenizer files
live at run level; compiled circuit weights are explicitly referenced through
`native_bundle.json`. Keep those immutable source artifacts available when moving
or loading a checkpoint.

## Evaluation

`examples/skill_eval_batch.tern` loads the model and 22 compiled components once and
creates independent decoder and circuit state for each prompt. It supplies only
the user prompt; all calls, arguments, forced replies and subsequent model tokens
are produced by native GPU execution. It records sample/force/token tensors for
offline scoring. Tokens after the first conversation stop marker are excluded.

`scripts/research_fuzzer_policy_eval.py` prepares fixed evaluation prompts and
scores two separate contracts:

- Exact final JSON value after the final `Answer:` marker.
- Exact reference workflow: every expert call's arguments/order, its GPU-forced
  continuation, and the final answer. Alternative valid plans are not certified by
  this stricter metric.

Call extraction was checked against 72 independent compiled-witness documents.
The fixed generation set has 4 training-family controls, 4 validation-family cases,
and 8 test-family cases. The original checkpoint baseline uses the identical eight
test prompts, with independent contexts and the same token budget. These are
preliminary generation counts; full token-loss
evaluation uses separate corpus files. No test scores enter checkpoint selection.

Checkpoint selection uses the expected per-processed-token 90/10 likelihood:

```
0.9 * workflow_supervised_fraction * workflow_masked_CE
  +0.1 * language_supervised_fraction * language_masked_CE
```

The fractions come from the exact validation windows; policy and rankings are
recorded before the final free-running evaluation. Preserve both the selected
checkpoint and the final checkpoint to make retention tradeoffs inspectable.

## Native session batching

`skill_runtime.queue_enabled` lets a session queue all component kernels,
composition and source routing in one GPU batch. Immutable input counts are cached
in engine descriptors to avoid host reads of GPU-bound artifact buffers at every
position. The standalone `step_enabled` API still owns its own batch. Integer
operations, attention probabilities, circuit clocks, kernel ordering and compiled
artifacts are unchanged.

Verification includes interpreter fixtures, native circuit/readout regression
checks, and bit-exact comparison with previously captured full-model traces before
using the batched path for final evaluation. Raw results and final metrics are
kept under `build/fuzzer_policy_training/`.

## Completed run and observed results

The capped run completed all 2097152 tokens in 881.6 seconds, with 32 checkpoints,
no swapping, and a sampled minimum of 31% free system memory. It processed 1894912
workflow tokens and 202240 language tokens. Peak measured process footprint was
3356036360 bytes. All GPU jobs were sequential and the slot was released afterwards.

On the fixed generation cases, the full model selected its own calls and arguments:

| checkpoint | training controls | validation-family answers | test-family answers | exact test reference workflows |
|---|---:|---:|---:|---:|
| original prepared checkpoint | not rerun | not rerun |0/8|0/8|
| validation-selected step 224 |1/4|4/4|8/8|6/8|
| predeclared final step 1024 |4/4|4/4|8/8|7/8|

The final checkpoint made real native skill calls on all eight test cases; the
original made none. The final mismatch used reversal instead of sorting before a
count, leaving the final answer unchanged. Correct final answers therefore do not
establish exact execution of every requested node. This is one training seed and
eight bounded synthetic test prompts, not a broad capability benchmark.

Every force decision and all 97 forced tokens across 1145 final-model positions
matched the independent full source-isolated specification. Calculator and sort
were positively invoked; loading 22 components does not mean every skill was
tested or trained. No host skill implementation supplied model actions.

Teacher-forced masked cross-entropy on 8192 positions per source:

| checkpoint | workflow validation | language replay | workflow test |
|---|---:|---:|---:|
| original |8.8724|3.1435|8.5954|
| validation-selected |0.0985|3.2160|0.2852|
| final |0.0838|3.4817|0.3090|

Longer training improved the four generation controls but worsened language
retention. The earlier checkpoint remains selected by the predeclared validation
mixture objective; the final checkpoint is reported separately, without selecting
it using test scores. Keep both to inspect the tradeoff.

The final model is `runs/pr289-policy-next6-20261108-capped/step_01024`; the
validation-selected model is `step_00224` in the same run. The compact checked-in
evidence is [verification/pr289_policy_training.json](verification/pr289_policy_training.json).
Full generation traces, per-source loss reports, executable hashes and data
manifests remain in the gitignored experiment directory.

Validation completed: 10 focused native circuit/model tests, 3 interpreter fixtures,
72 gold scorer documents, and 212 bit-exact original positions across four full-model
trace comparisons. The repository-wide pre-merge check was not run.
