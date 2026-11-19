# M5c graph-policy RL experiment

Completed 2026-11-15 using the full `tools-unified-m5c/step_05860` checkpoint.
The batched RL run did not improve exact task success over its starting model,
and stopping became less reliable. No trained checkpoint was promoted.

| Checkpoint | Exact tasks / 72 | Correct answers / 72 | Explicit stops / 72 | Language CE |
| --- | ---: | ---: | ---: | ---: |
| Starting M5c | 23 | 31 | 72 | 3.864823 |
| Batched RL + auxiliary losses | 23 | 31 | 65 | 3.852786 |
| Batched auxiliary-only control | 22 | 33 | 72 | 3.853251 |
| Initial per-sequence RL, one graph/update | 6 | 8 | 67 | 3.853718 |
| Initial auxiliary-only control, one graph/update | 19 | 25 | 72 | 3.867096 |

Exact success requires the correct answer, the requested ordered tool calls,
valid output, and explicit stopping within the rollout budget. Batched RL gained
two cases and lost two relative to M5c. Its one-case lead over the matched control
does not demonstrate an RL-specific gain. The initial 24-case screening scores
were respectively 7, 7, 7, 1, and 6 exact successes.

## Batching and execution

Each batched update combines four independent graphs, with four attempts per
graph and a separate reward baseline for each graph. Four graph-teacher rows and
four language-replay rows bring the batch to 24 separate conversations. Two rows
at a time execute on Metal; int64 gradients accumulate on device across twelve
microbatches before one optimizer update. Generation remains sequential.
The longest training row was 453 tokens for RL and 412 for its control.

Both runs used the same first 64 training graphs, 256 sampled attempts, and 16
optimizer updates. RL took 279.4 seconds and its control 278.2 seconds in the
recorded training loop, including rollout generation, model loading, updates,
and checkpoint writing; evaluation is outside that interval. The earlier
64-update runs took about 706 seconds each. These are end-to-end run timings,
not kernel benchmarks. Batching, normalization, and optimizer update count changed
together, so the difference is not an isolated batching ablation.

The full integer language model runs on Metal. Six exported circuit components
(calc, sort, big, VM, bind, echo) execute on CPU through the C circuit executor;
every consumed circuit token is checked against an independent specification.
Forced outputs and prompts have zero direct loss weight. Other packaged skills,
including filesystem and actor-related capabilities, were not evaluated here.

## Objective and validation

The batched objective uses group-mean REINFORCE, graph-teacher CE with weight
0.05, and masked language-replay CE with weight 0.2. The control sets policy weight
to zero. The shared token denominator within each graph's attempt group makes
common action-prefix gradients cancel under zero-sum advantages. The first
experiment normalized each attempt separately, which breaks that cancellation
when attempt lengths differ and accompanied a substantial tool-use regression.

Twenty-two tests passed, covering masks, signed gradients, independent graph
baselines, and CPU/Metal parity with the independent integer reference. Flat and
grouped heads, accumulated optimizer state, and a resumed ternary embedding
update are covered. GPU accumulation clears sparse gradients and rebuilds row
flags and norm statistics before the optimizer reads the averaged gradient.

## Scope and reproducibility

The generator prepared 128 training examples; only the first 64 were consumed.
Evaluation graph shapes, phrasing sets, and operand keys are excluded from this
training split. Historical M5b/M5c graph keys were excluded too; this does not
establish absence from every historical corpus. The expanded evaluation set has
96 examples: the original 24 screening examples and 72 additional cases. The
72-case set was frozen before the initial run finished, but its initial results
were seen before the batched experiment. It is held out from gradients, not an
untouched final benchmark after all method choices. Only one training seed was run.

Language CE uses the first 4,096 positions (3,884 unmasked targets) from the
matching-tokenizer validation corpus. All runs passed the local +0.03-nat gate;
this small panel does not establish general language retention. Greedy tool
evaluation uses the raw unmasked policy distribution, so these scores must not
be substituted for deployed masked-sampler results.

See [summary.json](summary.json) for exact configurations, checkpoint paths,
dataset fingerprints, counts, and timings; [confirmation_scores.json](confirmation_scores.json)
and [confirmation_cases.json](confirmation_cases.json) contain per-case outcomes
and inputs. The four update-log files preserve training metrics separately from
held-out outcomes. Local run directories retain full token tapes and checkpoints.
Reproduction commands and objective details are in [the runner documentation](../../graph_rl.md).
