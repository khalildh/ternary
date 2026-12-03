# Integrated n-ary sparse cells and learned factors

This is a **discrete affine-parity ablation** of a sparse tensor and a Tern-learned higher-order rule. The subsequent [continuous-energy integration](integrated_nary_energy.md) tests the intended learned product energy with the same sparse-cell construction. The [Tern program](../examples/integrated_nary_memory.tern) trains both memories on the **same stored tuples**, queries them separately, and also returns the union of their answers. The [raw output](../examples/integrated_nary_memory_results.txt) records every seed and condition. Python invokes the Tern compiler; it does not train or score either memory.

## Answer-set definition

For cue `c` with missing positions and an allowed error count `e`, the true answer set contains **every rule-valid tuple whose observed positions differ from `c` in at most `e` places**. Missing positions impose no constraint. This includes valid tuples never stored. The query enumerates the bounded cue-error ball before either model evaluates candidates, so a weak tensor hit cannot hide a factor-generated completion. This exhaustive procedure is feasible at five or eight binary roles, but is not a scalable decoder for large arity.

The factor-only system accepts a candidate satisfying every learned affine parity constraint. If it learned no constraint, it **abstains** rather than calling every tuple a prediction. The tensor-only system accepts a candidate whose sparse-cell contraction exceeds a threshold. The combined system accepts the **union**, with no weighted ranking or test-derived tuning. This union is deliberately permissive: it preserves factor completeness but can add tensor false positives.

An exact set of training tuples is used **only after candidate generation**, to label each returned answer `observed` or `predicted but unrecorded`. A tensor hit alone never grants the `observed` label. The hidden rule is used only to construct the initial valid pool and to score returned sets; it is not given to either learner.

## Protocol

Five tasks: even parity at arity 5 and 8, two independent four-role parity rules at arity 8, eight-role copy, and a fixed seeded random eight-role rule. For each of three seeds, half the valid tuples train both models and half are withheld. Eight withheld tuples per seed produce cues with one or two missing roles at arity 5, or one or three at arity 8. Each cue has either zero or one corrupted observed bit, with an evaluation budget matching that corruption. The complete true set is evaluated for each cue, not just the source tuple.

Each role value has a stable width-8, sparsity-2 **signed** code. The two bit values share one coordinate, so tensor contractions can interfere. Each stored tuple makes 32 seeded matching writes, with one active coordinate selected per role; signed writes are added into materialized keyed cells. The score of a full candidate is the exact contraction over its `2^n` code-coordinate combinations. A second condition deletes about 20% of occupied cells independently. Each tensor threshold is the **minimum score of the stored training tuples under that cell condition**. This guarantees stored tuples pass their own full-state readout, but uses no held-out labels. Recalibration after deletion can lower the threshold, so cell loss need not monotonically lower recall.

The Tern factor learner uses binary elimination on positive training tuples to find an affine parity basis. Its factors do not use Python checkpoints or the hidden task rule.

## Results

Each row below pools **24 cues** (three seeds × eight withheld source tuples), using the harder condition: two missing roles at arity 5 or three at arity 8, plus one corrupted observed bit. Entries are `true positives / false positives / false negatives` against the full answer set. The full output also covers clean cues and fewer missing roles.

| Task | Cells deleted | Factor only | Tensor only | Union |
|---|---:|---:|---:|---:|
| Parity 5 | 0% | 192 / 0 / 0 | 90 / 66 / 102 | 192 / 66 / 0 |
| Parity 5 | ~20% | 192 / 0 / 0 | 107 / 100 / 85 | 192 / 100 / 0 |
| Parity 8 | 0% | 576 / 0 / 0 | 525 / 516 / 51 | 576 / 516 / 0 |
| Parity 8 | ~20% | 576 / 0 / 0 | 526 / 513 / 50 | 576 / 513 / 0 |
| Two four-role rules | 0% | 312 / 0 / 0 | 204 / 518 / 108 | 312 / 518 / 0 |
| Two four-role rules | ~20% | 312 / 0 / 0 | 200 / 507 / 112 | 312 / 507 / 0 |
| Copy 8 | 0% | 608 / 0 / 0 | 556 / 233 / 52 | 608 / 233 / 0 |
| Copy 8 | ~20% | 608 / 0 / 0 | 566 / 306 / 42 | 608 / 306 / 0 |
| Random 8 | 0% | 0 / 0 / 577 | 514 / 516 / 63 | 514 / 516 / 63 |
| Random 8 | ~20% | 0 / 0 / 577 | 528 / 525 / 49 | 528 / 525 / 49 |

On the four structured tasks, the factor learner returned **every valid completion, including every valid unrecorded completion, with no false answer** in all tested conditions. The tensor often recovered valid tuples but also returned many invalid ones. Unioning it with the complete factor output preserved recall and reduced precision; it did **not** earn its extra memory or query cost here. For example, on parity 8 with one cue error and three missing roles, the union added 516 false answer occurrences to the factor-only result at zero cell loss.

On random 8, no affine factor was learned. The tensor recovered 514 of 577 valid answer occurrences in the selected condition, but added 516 invalid ones: precision `514/(514+516) = 49.9%`. It also recovered 221 of 284 valid **unrecorded** answer occurrences, accompanied by those false positives. This is weak associative evidence, not successful learning of the random rule. After cell loss, the lower training-calibrated threshold raised recall and false positives together.

The `observed` label is exact membership in the training set. The `predicted but unrecorded` label is only a model claim. A returned unrecorded tuple can be either valid or false; the hidden rule determines that distinction in this evaluation. Counts in the output are per cue-answer occurrence, so the same tuple can contribute to several cues.

## Cost and limits

At zero cell loss, average occupied-cell counts across seeds were 121 (parity 5), 1,474 (parity 8), 834 (two four-role rules), 1,429 (copy 8), and 1,476 (random 8). A packed lower bound with a 2-byte address for arity 5 or 3-byte address for arity 8 plus a 4-byte signed counter is about **0.7 KB, 10.3 KB, 5.8 KB, 10.0 KB, and 10.3 KB**, respectively. A bitset exact-membership record adds 4 bytes at arity 5 or 32 bytes at arity 8; factor masks/signs and code rules add more. The implementation uses Tern maps and sets, whose actual allocator and index overhead is **not** captured by those packed lower bounds.

The measured end-to-end combined query loop in the harder zero-loss condition averaged about 0.76 ms per parity-5 cue and 20–25 ms per eight-role cue in the saved local run. That loop evaluates every candidate in the bounded error ball and computes tensor scores for each, even when factors already give an exact set. Component timings show the tensor contraction dominates. These times vary between local runs, are not an indexed or factor-aware decoder benchmark, and do not scale independently of `N`.

The result answers the initial integration question narrowly: we **can** preserve factor-generated unseen completions while reading materialized sparse cells and labeling exact observations. The naive union does **not** improve the structured cases; the current tensor signal is too permissive. A useful next design would need a principled way to use tensor evidence without turning ambiguous cell overlap into false answers, and a task where the learned factor family is useful but imperfect. The random-rule control shows that tensor recall alone is not enough.

## Reproduce

From this branch's repository root:

```bash
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/integrated_nary_memory.tern --run \
  > examples/integrated_nary_memory_results.txt
```

The program fixes all seeds and prints model sizes, learned factor codes, threshold values, per-condition confusion counts, unseen-answer counts, observed labels, and timing components.
