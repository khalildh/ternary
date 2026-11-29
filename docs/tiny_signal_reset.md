# Tiny behavioral differences amid large irrelevant variation

The controlled stress test finds a benefit for behavior-derived coding: with the
largest distractors, both a linear perceptron and a behavior-group mean encoder
preserve all 1,152 held-out trajectories, whereas raw, coordinate-normalized and
covariance-whitened e-means lose accuracy. All methods use eight codes.

**This is an engineered codec-boundary representation, not a claim that the
teacher naturally learned this geometry.** The delayed-query teacher remains
frozen and correct. The experiment isolates the distinction between numerical
similarity and behavioral importance; it does not establish general superiority
over clustering.

## Controlled representation

Start from the same three integer triadic teachers used in the previous
[delayed-query comparison](delayed_query_reset.md). They still loop for 12 steps,
remember three bits and answer read commands that arrive later. The model's
original nuisance inputs are fixed to zero for this experiment.

At a reset boundary, take the 17 persistent Q8 hidden features and append four
independent signed distractor coordinates with amplitude 0, 256 or 16,384.
Pad to 32 dimensions and apply a seeded signed/permuted Hadamard transform.
Its matrix satisfies `R @ R.T = 32 I`, verified exactly. This mixes nuisance and
signal across observed coordinates without destroying information. The noise
has no relation to the remembered bits or correct answers. It is supplied only
to the codec view; the frozen teacher does not consume it.

The decoder returns an observed original hidden state, and the same teacher
continues looping. The auxiliary nuisance source is not a channel carrying
relevant memory. Neither encoder receives future runtime commands or correct
answers. Teacher queries are used during behavior-codec fitting only.

A paired measurement flips one relevant bit versus one nuisance bit at a fixed
training phase. At amplitude 16,384, the nuisance flip's Euclidean displacement
is approximately 431–604 times larger across the seeds, yet only the relevant
flip changes the required later answer. The exact squared distances are archived;
this is a measured pair per seed, not a bound over every hidden-state pair.

## Fitting and evaluation

There are 256 fitting states: eight relevant memories, four wait-history phases
(after steps 2/4/6/8), and eight even-parity nuisance patterns. Behavior signatures
come from probing each state with each of the three possible next read commands.
No explicit bit labels enter encoder fitting.

Two behavior-derived encoders are evaluated:

- A previous-style integer multiclass perceptron, with a fixed 500-epoch budget.
  It reaches zero fitting errors after one epoch in all runs.
- An exact equal-count behavior-group mean classifier, using integer sums rather
  than rounded group means. Representatives are observed states. This is a new
  encoder variant, not a silent change to the earlier perceptron.

E-means uses the same repo-derived signed-vector sum/count EMA as the previous
comparison: eight states, batch 32, alpha 1/4, 24 epochs and 16 k-means++ restarts
per preprocessing family. All decoders use observed nearest-member states,
preventing failure from merely averaging incompatible hidden vectors.

Preprocessing families are raw coordinates, per-coordinate standardization, and
integer covariance whitening. Standardization uses Q20 outputs so small signals
are not rounded away by a coarse output scale. Whitening uses integer Cholesky
with Q16 factors, a variance-one ridge and 16 guard bits during the triangular
solve. Wide intermediate cancellation falls back to exact Python integer
arithmetic. No floating matrix factorization is used.

For each family, retain both the lowest-SSE candidate and the candidate selected
by task validation. Validation uses even-parity nuisance patterns, three query
orders and read steps 3/6/9. Held-out evaluation uses odd parity, all six orders
and read steps 4/8/12: 384 trajectories per seed. Choices are fixed before that
held-out evaluation. Task-validated selection is not fully unsupervised; the SSE
selection is. The teacher's original training is not held out.

## Results

Complete 12-step trajectories, reset every two steps, pooled across three seeds:

| Codec | No added distractor | Amplitude 256 | Amplitude 16,384 |
| --- | ---: | ---: | ---: |
| Behavior-derived perceptron | 100% | 100% | 100% |
| Behavior-group mean encoder | 100% | 100% | 100% |
| Raw e-means, SSE selection | 100% | 32.4% | 16.1% |
| Coordinate-normalized e-means, SSE selection | 100% | 34.4% | 30.0% |
| Whitened e-means, SSE selection | 17.4% | 16.8% | 18.8% |
| Whitened e-means, task-validation selection | 27.8% | 25.8% | 21.9% |

All behavior-derived variants also reach 100% at reset intervals 1 and 4 with
nonzero distractors. With no added distractors, the perceptron reaches 91.7% at
interval 1 despite perfect fitting; its interval-2/4 scores and the mean encoder
are perfect. That failure is retained, not omitted. The original internal model
is perfect throughout.

Whitening is not a universal fix here: it also performs poorly at zero distractor
amplitude. It changes which differences receive emphasis without knowing which
ones matter to the task. We have not established the mechanism of each whitening
failure or exhaustively searched metrics and regularization strengths.

## What this supports

Behavior-derived coding benefits from information that geometry-only e-means
does not receive: predictions of what the model will do under different queries.
When large irrelevant differences dominate the metric, that supervision can
identify useful distinctions and preserve answers. This is a controlled
illustration of predictive state abstraction, not proof that e-means cannot
succeed with another metric or that the method will help on natural language.
A learned behavior-aware metric for clustering could narrow or remove the gap.

This result does not undo the earlier finding that well-tuned e-means matches
behavior-derived coding on the unmodified representation. Both results matter:
the advantage depends on the representation and objective.

## Validation and reproduction

Tests cover exact mixing, cancellation of balanced distractors, split isolation,
and integer whitening on full-rank data with widely separated scales. The first
whitening implementation rounded each solved coordinate too early; a test caught
its error amplification. Final runs use guard bits, and the covariance test
checks near-unit variances and small off-diagonal covariance after whitening.
Only corrected runs are in the primary results archive. **52 CPU tests passed.**

All model, encoder, clustering and whitening arithmetic is integer CPU. Formatting
percentages and distance ratios is reporting, not model arithmetic. Checkpoints
remain local; [raw records](results/tiny_signal_reset/README.md) include all seeds,
all preprocessing failures, every restart, encoder errors and source hashes.

```sh
export TERN_NO_GPU=1 TERN_DEVICE=cpu
for seed in 0 1 2; do
  python -m triadic.tiny_signal_reset --seed "$seed" \
    --checkpoint "build/delayed-query/s${seed}.npz" \
    --out "build/tiny-signal-final/s${seed}.json"
  python -m triadic.tiny_signal_encoder_control --seed "$seed" \
    --checkpoint "build/delayed-query/s${seed}.npz" \
    --out "build/tiny-signal-final/perceptron-s${seed}.json"
done
python -m triadic.tiny_signal_report --runs build/tiny-signal-final \
  --out docs/results/tiny_signal_reset
python -m pytest -q -n0 tests/test_tiny_signal_reset.py
```

## Follow-up on learned states

The [fresh concurrent-stream experiment](natural_reset.md) removes the engineered
codec geometry. Raw eight-state e-means matches 100% at reset intervals 1/2/4;
the behavior-derived codec ties at 1/2 and misses seven trajectories at interval 4.
Thus this stress-test advantage has not carried over to that unmodified learned
representation. Both positive and negative findings are retained.
