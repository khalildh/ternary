# Better clustering matches the behavior-derived reset

**Both multi-start Lloyd and a repo-derived integer e-means adaptation reach
100% with eight states**, across all three seeds and reset intervals 1/2/4.
The purely unsupervised SSE-selected winners succeed; task-based selection is
not necessary. The earlier eight-centroid control was under-optimized. This
supersedes an interpretation that behavior-derived coding needs fewer states
than clustering on this toy.

## Fixed protocol

Reuse the three frozen teachers, 512 wait-history fitting states and odd-parity
nuisance evaluation split from [the delayed-query test](delayed_query_reset.md).
Every algorithm gets eight clusters. The search is fixed before held-out scoring:

- Lloyd updates or e-means sum/count EMA updates.
- Raw coordinates or per-coordinate integer standardization (integer mean,
  integer square-root variance, Q8 rescaling; no floating tensor arithmetic).
- Sixteen deterministic k-means++ restarts for each of the four families.
- Preserve two selections per family: minimum fitting SSE, and highest
  training-side task-validation accuracy with SSE as the tie-break.

Validation uses only even-parity nuisance patterns, three query orders, and read
steps 3/6/9. Evaluation uses odd parity, all six orders, and read steps 4/8/12.
All choices are frozen before evaluation. Validation-based selection uses task
behavior and should not be called fully unsupervised. The SSE selection is fully
unsupervised within each predefined family; no task answers or teacher probes
are used to choose its winner. Comparing families after evaluation does not
constitute a separately held-out estimate of a universal model-selection rule.

The raw-coordinate SSE winners reach 384/384 in every seed at every interval,
for both algorithms. Coordinate standardization harms performance here; all
those failed candidates remain in the archive. Of 16 raw-coordinate restarts,
10/7/9 Lloyd candidates and 10/7/8 e-means candidates achieve perfect validation
accuracy (seeds 0/1/2). Success is not confined to one lucky restart.

## What “e-means” means here

The implementation follows the existing `htm/core.py` integer sum/count update:
`S <- S - rshr(S, shift) + rshr(batch_sum * scale, shift)`, and likewise for
counts. It imports that module's `rshr` directly. Centers are the integer ratio
of sums to counts. Fixed settings are batch 32, alpha 1/4, 24 shuffled epochs and
Q20 counts. This avoids floating-point scaling-law setup.

The repo pooler operates on binary inputs with overlap competition. This test
adapts its EMA rule to signed hidden vectors with squared-distance assignment,
k-means++ initialization, and representative hidden-state decoding. It is not
an unchanged invocation of the HTM pooler or a reproduction of all features of
the external e-means implementation. Empty final clusters decode to their
nearest observed state; final occupancy is recorded.

## Exact implementation and fair runtime comparison

Squared-distance selection is exactly equivalent to maximizing
`2 * x @ center.T - sum(center * center)`, because the input norm is common to
all centers. For raw coordinates this is one integer linear classifier, with
center norms stored as biases, followed by a representative-state lookup.
Tests verify exact predictions and tie behavior against explicit distances;
complete trajectories also match at every evaluated reset interval.

We benchmark both the direct implementation and this exact linearized version.
The behavior-derived encoder and each linearized clustering codec have **2,688
bytes of persistent int64 arrays**, including their eight decoded 24-dimensional
states. Each has a measured peak of **157,944 traced bytes** for one 384-state
codec call. These are codec allocations, not whole-model RAM or process RSS;
Python object metadata and the common teacher are not counted as codec arrays.
No bit-packed storage is claimed.

Across the three sequential seed runs, median batch-384 codec times are:

| Method | Seed 0 | Seed 1 | Seed 2 |
| --- | ---: | ---: | ---: |
| Behavior-derived | 74.15 µs | 74.66 µs | 114.25 µs |
| Linearized Lloyd | 68.43 µs | 68.37 µs | 107.88 µs |
| Linearized e-means | 68.73 µs | 68.47 µs | 107.81 µs |

The isolated clustering codecs are modestly faster here. Full 12-step loop
medians span roughly 43–72 ms for all three methods and are similar within a seed.
Timing varies on this shared machine; these measurements do not establish a
robust end-to-end speed advantage. Runs are sequential, methods interleaved in
random order, warmed up, with 11 codec timing rounds and seven full-loop rounds.
The complete timing vectors and batch-1/64 measurements are archived.

Search costs are also reported separately: our behavior-derived codec fits
quickly, whereas the clustering workflow evaluates 16 restarts per family.
These are different training procedures and budgets, not evidence of an intrinsic
training-speed advantage.

## Interpretation

On this task, stronger unsupervised clustering matches behavior-derived coding
in accuracy, state count and persistent array storage. The earlier accuracy gap
was not evidence of a fundamental state-efficiency advantage. Behavior-derived
coding remains an alternative way to identify useful states, but this experiment
provides no accuracy, memory or inference-speed win over well-initialized,
multi-start clustering. Generalization to other task families remains untested.

**48 CPU tests passed.**

[Full results and raw records](results/cluster_reset_comparison/README.md) retain
all settings and failures. All model, clustering and classifier arithmetic is
integer CPU; only timers and formatted reports use floating-point scalars.

```sh
export TERN_NO_GPU=1 TERN_DEVICE=cpu
for seed in 0 1 2; do
  python -m triadic.cluster_reset_compare --seed "$seed" \
    --checkpoint "build/delayed-query/s${seed}.npz" \
    --out "build/cluster-reset-final/s${seed}.json"
done
python -m triadic.cluster_reset_report --runs build/cluster-reset-final \
  --out docs/results/cluster_reset_comparison
python -m pytest -q -n0 tests/test_cluster_reset_compare.py
```

A subsequent [controlled geometry stress test](tiny_signal_reset.md) appends and
mixes large independent distractors at the codec boundary. It finds a benefit
for behavior supervision in that engineered setting, without changing the
conclusion above for the original representation.
