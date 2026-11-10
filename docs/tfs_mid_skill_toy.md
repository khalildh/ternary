# A compiled skill between transformer blocks: matched CPU experiment

The same trained d128/L4 integer hybrid answers all 72 held-out tasks and all
480 tasks with operands outside the training range correctly through either
delivery path. Executing the skill after block 2 removes one token pass and
took 9.65% less total time in the paired CPU measurement. These results concern
this bounded toy, not a production-model speedup.

This follows [the isolated-region toy](tfs_region_toy.md), PR #374. That toy
controlled a sequence of complete transformer passes. Here the compiled skill
actually executes **inside `Decoder.forward_rows`**, after block 2 and before
block 3's normalization, QKV projection, and attention. The final output is
predicted by the model; no circuit writes the answer logits.

## Task and matched paths

The question has six structured tokens:

```text
BOS  codebook_A_or_B  number_a  PLUS  number_b  EQ
```

The compiled skill computes bounded addition, with operands and sum in 0..30.
The model must translate that result into a label from one of two fixed random
codebooks, selected by the question, then emit `END`. The circuit knows neither
codebook. This tests learned use of a result and the request context, rather
than counting a forced numeric answer as model success.

Both paths use the **same checkpoint, skill weights, question, and greedy
decoding**, and receive equal exposure to every training task:

```text
Between layers:
  EQ → blocks 1–2 → compiled addition → fixed result encoding → blocks 3–4
                                                                     ↓
                                                              learned label

Token-mediated:
  EQ → blocks 1–4 → compiled addition → force one numeric result token
                                                ↓
                                         blocks 1–4 → learned label
```

The token-mediated baseline is a minimal implementation of the current
sidecar/readout pattern for this same skill. It is not the production calculator
with its decimal-token protocol or the full 22-skill decoder. Both sidecar and
mid-layer variants evaluate the circuit on every processed token; the compiled
validity gate silences it outside the exact request grammar. Neither variant
forces the label or `END`. No result/end wrapper tokens inflate the baseline.

`examples/wire/mid_add_net.tern` exports parsing, bounds checks, addition, and
31 exact one-hot result wires as ternary-weight ReGLUs. The runner supplies the
last six visible token IDs. It does not compute the sum or look up the correct
label. The result encoding is a frozen 31×128 signed matrix with Q16 scale
65536. The transformer learns to consume that encoding in its remaining blocks;
the encoding matrix and arithmetic circuit are **not trained**.

## CPU training

The native trainer uses the repository's existing integer forward, backward,
optimizer, and `set_latent` residual-add hook. Settings: d128, four blocks, four
heads, F8, KVQ4, vocabulary 69, batch 32, sequence length 8, seed 0, peak LR .003
in Q32, 10% warmup, and the existing schedule.

There are 440 training tasks, each rendered in both delivery modes (880 rows).
Each update draws 16 tasks and includes both modes for each task. The run
completed 3,000 updates, 768,000 input positions, and 192,000 supervised targets
in **165.315 seconds** on CPU with two native threads. Only the learned label and
`END` contribute to loss; numeric results and question tokens do not.

Training precomputes the frozen skill's input-only outputs and result-encoding
shifts. Those shifts enter after block 2 through the native hook; gradients
train the backbone through the addition and its clamp. Inference executes the
actual exported skill at that same boundary. Tests verify every block residual
and every logit is bit-identical between the native training forward and the
live-skill inference path, on random and on the trained weights.

Training operands are 0..15. Unordered operand pairs are split, so reversing a
held-out pair does not put it in training. Diagonal and adjacent pairs remain
in training to expose every possible sum and its two labels. The held-out split
has 72 tasks. The 480 out-of-range tasks use at least one operand in 16..30, with
the sum still in 0..30: new operand combinations/roles, **not unseen result
labels**. Dataset seeds and all tasks are committed in the evidence.

Checkpoint: `build/mid_skill/trained/step_03000`. Training's near-zero integer
loss has the existing approximation floor and can print small negative values;
the result claims below use exact generated answers.

## Results and causal controls

Each answer must have both the correct learned label and `END`.

| Condition | Held-out pairs | Operands outside training range |
|---|---:|---:|
| Skill between blocks 2 and 3 | **72/72** | **480/480** |
| Same skill through a numeric result token | **72/72** | **480/480** |
| Skill disabled, no result supplied | 4/72 | 45/480 |
| Incorrect mid-layer result, `(sum+1) mod 31` | 0/72 | 0/480 |
| Incorrect numeric result token | 0/72 | 0/480 |
| Same encoding moved after block 4 | 30/72 | 241/480 |

The wrong-result intervention makes the mid-layer model predict the label of
the deliberately corrupted result in **72/72 + 480/480** cases. The token
baseline follows that corrupted result in 72/72 + 478/480 cases. This is evidence
that the model uses the supplied result, rather than solving the benchmark
independently of the skill. Moving the encoding after block 4 is an **untrained
placement ablation**, not an independently trained alternative architecture.

The trained-weight activation checks show that injection changes all 128
residual channels at the boundary, all 128 final residual channels, and all 69
logits in the recorded diagnostic. The first two blocks' K/V remain identical;
the upper blocks' K/V change. Zero bridge and disabled execution match ordinary
decoding bit for bit. Thus the intervention happens before upper-layer
computation, not just at output selection.

Isolation tests reuse the compiled ownership mask from the region toy. Changing
private-prefix token values **and length** leaves every visible-question logit
and all of its per-layer K/V exactly equal. The skill sees the permitted token
view only. Region labels are supplied by these tests; this runner does not add
actor scheduling or a general prompt/quotation protocol.

## Timing and computation

Timing uses the 72 held-out tasks, three repeats, 216 matched pairs, and random
condition order per pair (seed 6401). Warmup precedes measurement. Decoder
construction is excluded equally; live circuit execution, result delivery, and
prediction of both learned output tokens are included. Trace/audit callbacks
are disabled in both conditions. Training has finished before timing begins.

| Measure | Between layers | Token-mediated |
|---|---:|---:|
| Total time, 216 runs | 4.434 s | 4.908 s |
| Median per task | 19.624 ms | 22.330 ms |
| Processed input positions per task | 7 | 8 |
| Transformer block-position evaluations | 28 | 32 |
| Dense causal query/key scores, all heads/blocks | 448 | 576 |
| Skill evaluations per task | 7 | 8 |

The total-time ratio is **0.9035**, or 9.65% less elapsed time (about 1.107×
throughput) in this run. This is one CPU machine, checkpoint, split, and workload;
the three repeats are timing repeats, not independent training seeds. It does
not establish a GPU or large-model speedup.

## Reproduce and inspect

```sh
TERN_DEVICE=cpu TERN_NO_GPU=1 TERN_THREADS=2 \
OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 \
python -m tfs.mid_skill_toy --out build/mid_skill_repro

TERN_DEVICE=cpu TERN_NO_GPU=1 python -m pytest -n0 -q \
  tests/test_mid_skill.py tests/test_tfs_region.py \
  tests/test_hybrid_decode.py::test_reference_decoder_is_the_training_forward \
  tests/test_hybrid_decode.py::test_reference_trit_queries
```

The runner refuses an existing output directory and runs generation, compilation,
training, and evaluation sequentially. Set `TERN_MID_SKILL_CHECKPOINT` to an
absolute trained checkpoint path to run `tests/test_mid_skill.py` against trained
weights. The recorded validation has **16 passing tests**, plus **3 tests on the
trained checkpoint** covering native-forward parity, isolation, and downstream
effects. Native and interpreted skill exporters produce 22 byte-identical files.

`docs/results/mid_skill_cpu/` contains the report, all scored episodes, paired
timings, dataset manifest, training/test logs, and source/checkpoint/export hashes.
Binaries and checkpoints remain local build artifacts. Source entry points:

- `tfs/mid_skill_data.py`: fixed skill, encoding, codebooks, and split.
- `examples/mid_skill_train.tern`: paired native CPU training.
- `tfs/mid_skill.py`: live skill execution at the block boundary and token baseline.
- `tfs/mid_skill_eval.py`: accuracy, interventions, isolation, and paired timing.
- `examples/mid_skill_probe.tern`: native/reference forward equivalence.

The new decoder callbacks default to `None`; ordinary decoding and the prior
region toy retain their existing behavior. This test does not cover learned
skill invocation, free-form number parsing, full actor conversations inside one
pass, continuous latent recurrence, the production checkpoint, or GPU kernels.
