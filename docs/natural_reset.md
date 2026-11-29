# Reset comparison on an unmodified learned representation

This experiment trains fresh integer recurrent models and compares codecs on
the hidden states those models actually learn. It removes the added noise and
mixing transform from the [controlled geometry stress test](tiny_signal_reset.md).
“Learned representation” here means a trained representation of a synthetic
memory/stream task, not a natural-language model or real-world dataset.

## Task and architecture

The model receives three bits to remember once, then processes a changing stream
of three-bit symbols. A command at each iteration requests either the current
stream symbol (one of eight outputs) or a remembered bit. Stream symbols matter
to the current computation but do not need to be retained once the next symbol
arrives. Both the initial memory bits and current stream bits use amplitude
8,192. There is no deliberately amplified nuisance input.

One shared triadic block loops for 12 iterations: dimension 32, triadic width 24,
one token and zero/frozen attention. Eight output coordinates and seven current
command/input coordinates are overwritten at the next iteration; all 17
persistent coordinates are used by the codecs. We do not select coordinates by
relevance or inject perturbations into them. A common Q16-to-Q8 integer conversion
is the only representation conversion before encoder/clustering preprocessing.

Three teachers train independently for 3,000 integer CPU updates, minibatch 32.
Most commands request stream decoding; approximately one quarter request memory,
and the final iteration always requests a memory bit. The teacher can learn how
to allocate its persistent state. Correct intermediate answers never become
state inputs.

## Codec comparison

Freeze each teacher. Codec fitting uses 16 sampled stream histories crossed with
all eight initial memories. Record the persistent states after steps 2/4/6/8/10,
yielding 640 states. Fitting histories request stream decoding only.

The behavior-derived codec probes each state with all three memory-read commands,
groups states by predicted responses, and learns a linear integer perceptron,
with quadratic features as a predefined fallback. It decodes to observed states.
No initial memory labels enter this fitting procedure.

E-means receives the same states and the same number of codes as the discovered
behavior groups. It uses the repo-derived sum/count EMA, batch 32, alpha 1/4,
24 epochs and 16 k-means++ restarts per family. Raw, coordinate-standardized and
integer covariance-whitened features are tested. It decodes to observed cluster
members rather than averages of possibly incompatible states.

Both lowest-SSE selection and task-validation selection are retained separately.
Validation uses 16 different stream histories, memory reads at steps 3/6/9, and
all eight memories. Evaluation uses 48 further histories and reads at steps
4/8/12: 384 episodes per seed, including all six orders of the memory queries.
Exact stream histories are checked for disjointness across these three sets.
All choices precede evaluation. Task-validation selection has access to task
performance; SSE selection does not. The teacher itself trains on the task
family, so this is not unseen-task generalization.

Complete accuracy requires all 12 outputs to be correct. Memory-read and stream
outputs are also scored separately to avoid conflating failed retention with
failed stream decoding. All reset intervals 1/2/4 are retained.

## Geometry diagnostic

Without modifying states, compare their changes across initial memories and
across stream histories at fixed phases. Report within-history and between-memory
squared variation, and paired distances for a memory-bit flip versus a stream
history change. Initial memory labels are used only for this descriptive report,
not encoder fitting or selection. These distances do not by themselves establish
which coordinates causally carry information.

## Reproduce

All model, gradient, optimizer, encoder, clustering and whitening arithmetic is
integer CPU; floating values are limited to timing/loss reports. Production
trainer code is unchanged. Output paths must be fresh.

```sh
export TERN_NO_GPU=1 TERN_DEVICE=cpu
for seed in 0 1 2; do
  python -m triadic.natural_reset --seed "$seed" --steps 3000 \
    --out "build/natural-reset/s${seed}.json"
done
python -m triadic.natural_reset_report --runs build/natural-reset \
  --out docs/results/natural_reset
python -m pytest -q -n0 tests/test_natural_reset.py
```

## Completed results: no behavior-derived advantage here

All three fresh teachers achieve 100% complete evaluation trajectories. Each
behavior codec discovers eight groups and fits a linear encoder with zero errors
in one epoch. E-means uses the same eight-state budget.

| Codec | Reset every 1 | Reset every 2 | Reset every 4 |
| --- | ---: | ---: | ---: |
| Behavior-derived | 1,152/1,152 | 1,152/1,152 | 1,145/1,152 |
| Raw e-means, SSE-selected | 1,152/1,152 | 1,152/1,152 | 1,152/1,152 |
| Raw e-means, task-validation-selected | 1,152/1,152 | 1,152/1,152 | 1,152/1,152 |
| Standardized e-means, SSE-selected | 422/1,152 | 577/1,152 | 725/1,152 |
| Whitened e-means, SSE-selected | 507/1,152 | 633/1,152 | 750/1,152 |

The seven behavior-codec failures are all in seed 1 at interval 4, and are memory
read errors. Stream decoding is perfect for every evaluated codec and interval.
The raw e-means winner does not need task-validation selection to succeed.
Normalization/whitening are not automatically beneficial: those preprocessing
variants lose useful memory distinctions here. Their failed results are retained.

At step 2, median squared distances for a remembered-bit flip are 5,695 / 4,431 /
9,045 across seeds; changing stream history gives 311 / 202 / 807. Thus in these
paired observations the memory change is about 11–22 times larger in squared
distance. Between-memory variation also exceeds within-memory variation. This
representation did not naturally exhibit the engineered stress test's tiny
behavioral signal beneath dominant irrelevant variation. These measurements are
descriptive and do not identify a causal mechanism for the reset failures.

The supported conclusion is **no accuracy or state-count advantage for the
behavior-derived reset on this new, unmodified learned representation**. Raw
e-means matches it and is slightly more reliable at interval 4. The earlier
stress test establishes a conditional possibility, not a benefit that has now
been demonstrated on naturally learned representations in general. This is still
one synthetic task family, and does not settle other models or real-world tasks.

**57 CPU tests passed.** [Full tables and raw records](results/natural_reset/README.md)
include all three seeds, both selection procedures, all intervals, fitting
histories, stream/memory accuracy, checkpoint/source hashes and geometry data.
