# Delayed-query memory: integer comparison with prior-work adaptations

This follow-up removes the earlier branch-commitment shortcut. Three bits arrive
once. Later commands ask for individual bits, in different orders, after resets.
The model cannot preserve just one early answer: it must remain able to answer
all three possible queries. Four independent nuisance bits are present initially
at twice the cue amplitude. Commands arrive only at their own iteration; the
future command sequence is unavailable to the recurrent computation.

## Task and data

A shared triadic block loops for 12 iterations (state dimension 24, branch width
16, one token, zero/frozen attention). Current output and command coordinates
are overwritten before each iteration and cannot carry memory to the next one.
Only the remaining 17 coordinates persist. Node/answer targets never enter the
forward state. Teacher training uses 3,000 integer CPU updates, minibatch 32,
random three-bit memories, four-bit nuisance patterns and independently drawn
read/wait commands. All methods use the same teacher checkpoint within a seed,
except the explicitly jointly fine-tuned SR variant.

Codec fitting uses 64 starting memories: all eight relevant bit patterns crossed
with the eight even-parity nuisance patterns. Only wait commands occur in these
fitting trajectories; states after steps 1–8 yield 512 training states. Held-out
codec evaluation uses odd-parity nuisance patterns and read-command histories
that were absent from codec fitting. Teacher training is not restricted to this
split. This is codec transfer within the delayed-query task, not transfer of the
teacher to an unseen task.

Evaluation enumerates all eight memories, 16 nuisance patterns and six query
orders: 768 cases per seed, 384 on each nuisance split. Queries arrive at steps
4, 8 and 12. Complete accuracy requires all 12 outputs, including wait outputs,
to be correct; answer accuracy separately counts the three read responses.
Reset intervals 1, 2 and 4 are evaluated. At interval 4, the first answer precedes
the first reset, but subsequent answers still require preserved memory.

## Methods and fidelity to prior work

- **Behavior-derived codec:** probe each fitting state with every possible next
  read command, group it by the teacher's predicted response vector, fit one
  integer classifier, and decode to observed representative states. This extends
  the earlier single-future grouping to a set of counterfactual queries. No true
  bit labels enter discovery. Inference uses only the current state. This is a
  finite predictive abstraction, not a proof of causal-state minimality or
  equivalence under every possible future input sequence.
- **Linear QBI control:** a three-bit binary linear encoder/decoder trained for
  3,000 reconstruction updates with identity STE and integer SGD.
- **Multilayer QBI adaptation:** a 17–32–3(binary)–32–17 quantized autoencoder,
  clipped ReLU hidden layers, identity STE, Q14 integer gradients and 5,000 SGD
  updates with remainder accumulation. It preserves the published reconstruction
  objective and bottleneck insertion, but uses binary quantization and different
  activations/optimizer. No optional policy-distillation fine-tuning is applied.
  It is not an exact reproduction of the paper's ternary network.
- **Unsupervised centroid controls:** integer Lloyd clustering with eight or 32
  representatives, then hard nearest-centroid replacement. These isolate
  geometry-based state compression. They are **not SR-RNN reproductions**.
- **Jointly fine-tuned SR adaptation:** eight learned centroids, dot-product
  probabilities and weighted-centroid transitions following equations 3 and 5
  of Wang & Niepert. Fixed-point integer softmax, temperature 1/4, and a triadic
  recurrent cell replace the paper's floating-point setup. Starting from the
  teacher, the cell and centroids receive 2,000 additional task updates at reset
  interval 2. Soft-mixture and hard-argmax evaluation are reported separately.
  Soft mixtures can transmit more information than an eight-state discrete code.
  SR sees additional task supervision and is not compute-matched to frozen
  post-training codecs. Its training nuisance patterns include both parity groups;
  the held-out label in the common table applies only to frozen-codec fitting.

The eight-state controls match the behavior codec's capacity if it discovers
all eight response patterns. Parameter counts, optimization objectives and
training budgets differ. The 32-centroid control explicitly spends more discrete
capacity. These experiments compare concrete integer adaptations, not the best
possible versions of the published methods. A weak adaptation does not establish
superiority over the original paper.

## References

- Koul, Greydanus & Fern, [Learning Finite State Representations of Recurrent
  Policy Networks](https://arxiv.org/abs/1811.12530): quantized autoencoder
  bottlenecks, reconstruction training, insertion and optional distillation.
- Wang & Niepert, [State-Regularized Recurrent Neural Networks](https://proceedings.mlr.press/v97/wang19j.html):
  jointly learned centroid transitions; both stochastic and weighted-mixture
  formulations.
- [Computational mechanics](https://csc.ucdavis.edu/~cmg/compmech/tutorials/cstgcm.pdf)
  motivates grouping states by predictive equivalence. Here only a finite probe
  set is observed; the stronger theoretical guarantees do not follow.

## Validation and reproduction

Tests check command causality, required bit information, centroid reconstruction,
linear/multilayer bottleneck positive controls, integer softmax normalization,
and centroid gradients against integer finite differences. Model and optimizer
arithmetic is integer CPU; only loss/timing reports use floating-point scalars.
Production trainer code is unchanged.

```sh
export TERN_NO_GPU=1 TERN_DEVICE=cpu
for seed in 0 1 2; do
  python -m triadic.delayed_query_reset --seed "$seed" \
    --out "build/delayed-query/s${seed}.json"
  python -m triadic.query_qbi_mlp --seed "$seed" \
    --checkpoint "build/delayed-query/s${seed}.npz" \
    --out "build/delayed-query/qbi-s${seed}.json"
  python -m triadic.state_regularized_query --seed "$seed" \
    --checkpoint "build/delayed-query/s${seed}.npz" \
    --out "build/delayed-query/sr-s${seed}.json"
done
python -m pytest -q -n0 tests/test_delayed_query_reset.py
```

## Completed results

**Follow-up correction:** [stronger eight-state clustering](cluster_reset_comparison.md)
now matches 100% across all seeds and intervals. The original single-initialization
clustering row below is retained as a historical control; it does not establish
a state-efficiency advantage for behavior-derived coding.

All three teachers are perfect on the evaluation set. At reset interval 2,
pooled complete-trajectory accuracy on the odd-parity nuisance split is:

| Method | Correct / 1,152 | Accuracy |
| --- | ---: | ---: |
| Internal teacher | 1,152 | 100% |
| Behavior-derived, eight codes | 1,152 | 100% |
| Linear binary QBI control | 206 | 17.9% |
| Multilayer binary QBI adaptation | 496 | 43.1% |
| Unsupervised eight centroids | 912 | 79.2% |
| Unsupervised 32 centroids | 1,152 | 100% |
| Joint SR adaptation, soft mixture | 816 | 70.8% |
| Joint SR adaptation, hard assignment | 240 | 20.8% |

Behavior-derived resets also achieve 100% at intervals 1 and 4 in every seed.
Discovery finds all eight response vectors; a linear classifier fits the 512
observed states with zero errors. Both nuisance splits are perfect. The
32-centroid control likewise succeeds at all intervals: this is not a unique
capability of behavior-derived coding.

The multilayer QBI runs occupy only 5/4/4 of their eight possible codes. They
reduce reconstruction error, but do not preserve every later query response.
The positive control verifies that the implementation can learn a binary memory;
these main-task runs still have substantial optimization limitations. No search
for the best architecture, optimizer or optional distillation was performed.

SR is strongly seed-dependent. Its soft interval-2 scores are 64/384, 368/384 and
384/384; the corresponding hard scores are 192/384, 0/384 and 48/384. In seeds 1
and 2, high soft-mixture accuracy therefore does not survive conversion to a
single selected centroid. In seed 0, hard assignment improves on the failed soft
run. No annealing or hyperparameter search was performed. Interval 2 was the
training interval; results at other intervals are execution-policy transfer.

The supported finding is that a behavior-derived eight-code reset preserved
answers to different *later* queries in this integer toy, while these geometric
and reconstruction adaptations needed more capacity or did not learn an equally
reliable discrete code. It is not evidence that the approach generally beats
QBI or SR-RNN, and it does not demonstrate speed or RAM savings. Parameter
storage includes decoder vectors; the numerical model uses integer master and
forward weights, not an all-ternary parameter constraint.

[Full three-seed tables and raw records](results/delayed_query_reset/README.md)
include all intervals, individual-answer accuracy, failures and provenance.
**42 CPU tests passed.** Archive regeneration:

```sh
python -m triadic.delayed_query_report --runs build/delayed-query \
  --out docs/results/delayed_query_reset
```
