# Testing FERN feedback in Tern's integer models

This follows the [32-node transfer and upstream language experiments](fern_transfer.md).
Both tests run on CPU. They leave the training configuration and the default
actor feedback unchanged.

## Actor execution

| Feedback | 4 calls | 8 calls | 16 calls | Total |
|---|---:|---:|---:|---:|
| Plain | 9/12 | 0/12 | 0/12 | 9/36 |
| Normalize | 12/12 | 12/12 | 12/12 | 36/36 |
| Reset every two | 12/12 | 12/12 | 12/12 | 36/36 |
| Reset every eight | 9/12 | 0/12 | 0/12 | 9/36 |

Normalization matched two-step resets with no discrete resets. Both
passed 372 state checks apiece. All four modes recorded zero forbidden
attention events. Keep both successful methods for a learned publisher
comparison. The small program set gives no basis for ranking them.

The units are complete chains. Each column uses four held-out programs with
the same random layouts for each of three frozen 32-node checkpoints.
That makes 12 distinct programs across the three lengths. These models
trained on graph walks, without actor tasks. A program is a supplied cycle
with executable nodes and a stop marker. Every transition selects a node
by argmax. There is no correction for a wrong selection.

The serializer supplies the selected operation with the last actual return.
The compiled child runs the operation and a fixed publisher returns its
numeric output. Completion requires the ordered calls, child results,
final answer, filesystem and halt to agree. This isolates node selection
and execution. Learned request generation and learned publication are
outside this test. The clock checks its explicit state around each latent
transition. Normalization changes only the query between passes, restoring
its original unit length. The reset controls re-embed the predicted node
every two or eight transitions.

[Per-checkpoint execution counts](results/fern_probe/integer_actor.json)

## Integer language modeling

Mean next-byte loss in nats across three seeds, lower is better.
The final column gives top-1 accuracy at the trained depth.

| Feedback | 1 pass | 4 | 16 | 32 | 64 | 128 | Accuracy at 4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Plain | 3.4519 | 3.4417 | 3.5190 | 3.5716 | 3.6149 | 3.6406 | 17.23% |
| Normalize | 3.4835 | 3.5044 | 3.5436 | 3.5433 | 3.5438 | 3.5441 | 16.41% |
| Projection | 3.4658 | 3.4839 | 3.5006 | 3.5004 | 3.5014 | 3.5018 | 16.97% |
| Anchor | 3.1996 | 3.1943 | 3.1944 | 3.1945 | 3.1945 | 3.1945 | 22.35% |

The anchor won at four passes on all three seeds against every control.
It reduced mean loss by 0.2474 nats relative to plain feedback. The
unigram baseline averaged 3.5561. Most of the anchor advantage was
already present after a single pass of the trained model, before the
feedback connection was used at inference. This suggests a benefit from
training with anchoring. Increasing depth from four to 128 added about
0.0002 nats. Keep four passes for a larger matched training trial and
include a separately trained single-pass control before considering a
change to production.

The model is Tern's integer reference with one shared attention and
triadic FFN block, width 32, two heads and a tied 256-byte vocabulary.
Each run sees 300 updates of two 24-byte sequences (14,400 targets with
replacement) from `docs/integer_hybrid.md`. Each pass scores the same
next-byte labels. We hold the four-pass FFN scaling fixed at evaluation.
Depth counts computations on the same input. The context is **24 bytes**
per sequence, so these runs give no evidence about four-million-token recall
or memory use.

The four variants share initialization and training windows within each
seed. The first pass always consumes the token embeddings. After scoring
each intermediate state h, normalization computes v = h × ||x₀|| / ||h||
per token, where x₀ is the initial embedding. Plain feedback returns h,
normalization returns v, projection returns Wv, and anchoring returns
x₀ + Wv. The latter two train the same extra 1,024 Q16 weights, initialized
to 0.35 I. W uses a signed 1/1024 step with 7/8 momentum and bounds of ±2.
The radius of x₀ is detached. Direct gradients from the additive path
accumulate into the tied embedding. The base optimizer is unchanged.

Each run scores the same 768 held-out targets sampled from
`docs/chat.md` and `docs/long_context.md` after offset 8192 in each file.
The unigram comparator uses add-one smoothing over each seed's actual
training targets. These are short technical passages, with three
initializations and a single training budget.

[Per-seed losses, accuracy counts and corpus hashes](results/fern_probe/integer_language.json)

## Reproduce

From the repository root with NumPy 2.4.6 and a C compiler available
as `clang` for the actor evaluator. The reported Linux run used GCC
under that name. Use a fresh tasks directory. The checkpoint training
step can be skipped if the earlier transfer files are available.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=build/fern-integer
mkdir -p "$out"
python -m tfs.actor_graph_curriculum "$out/tasks" --per-length 8 --test-count 8
for seed in 0 1 2; do
    python -m triadic.fern_transfer train "$out" --seed "$seed"
    python -m triadic.fern_actor "$out/tasks" "$out/model$seed.npz" --seed "$seed" --count 4 > "$out/actor$seed.jsonl"
    python -m triadic.fern_language --seed "$seed" > "$out/lm$seed.jsonl"
done
python -m triadic.fern_report "$out" "$out/summary"
python -m pytest -n0 -q tests/test_fern_language.py tests/test_latent_actor_chains.py tests/test_fern_transfer.py tests/test_fern_probe.py tests/test_step_loops.py tests/test_hybrid_step_loops.py
```
