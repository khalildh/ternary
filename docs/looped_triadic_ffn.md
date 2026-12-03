# Integer looped triadic FFN CPU experiment

This experiment repeats the existing triadic FFN on the evolving residual, with
shared parameters and one attention operation per layer. It compares 1, 2, and 4
iterations against wider, single-pass triadic FFNs. It is a small training
experiment in the NumPy integer reference, not a modification to the native,
Metal, browser, or M5c decoder.

Across three seeds, looping trained successfully with the same 21,600 parameters,
but the outcome was task-dependent. The wider controls had lower text loss in
every paired seed: means 1.751 nats versus 1.775 for two loops and 1.770 for four
loops (current: 1.762). Two loops had the best mean Boolean accuracy, 60.68%
versus the current model's 50%, but with a 9.25-point sample standard deviation.
Four loops averaged 55.47%; wider controls averaged 54.95% and 55.73%. None of
these means exceeds the 67.19% root-operator shortcut. This supports a working
integer recurrence and a possible task-specific learning benefit, not reliable
Boolean evaluation or a general quality advantage over widening.

## What repeats

Let `base(h)` be the existing integer FFN's **complete residual update**, including
its RMS normalization, two code projections, code normalization and quantization,
pair products, cube projection, and output clamp. The recurrence is:

```text
h0 = residual after attention
alpha = isqrt(2^32 // K)             # Q16 approximation to 1/sqrt(K)
for r in 0 .. K-1:
    full = base(hr)
    h[r+1] = clamp32(hr + rshr((full - hr) * alpha, 16))
```

The normalization gain, `xy`, and `C` weights are shared. Each iteration has a
separate tape and stochastic gradient-rounding stream. Backpropagation traverses
all iterations in reverse, sums the shared gradients, then performs **one** SRM
optimizer update per training batch. The residual identity path is not multiplied
by alpha. This uses the reference trainer's integer straight-through gradient
approximations; it is not an exact derivative of discrete rounding or clipping.
The original update clamps before residual scaling; the implementation retains
that order. Gradient contributions retain the reference's individual clipping,
then their sum is saturated before the ordinary optimizer path.

`K=1` delegates to the existing implementation without arithmetic or RNG changes.
Tests compare logits, gradients, losses and optimizer states exactly. The suite
therefore trains `current` once as the `loop1` condition, rather than presenting
two identical runs as independent evidence.

Only the FFN repeats. Tokens do not exchange new information through attention
between FFN iterations. There is no adaptive halting. The `1/sqrt(K)` residual
scaling is part of the tested architecture, so this does not isolate recurrence
from residual scaling or establish the best scaling rule.

## Controls and budgets

All conditions use a one-layer causal byte transformer: vocabulary 256, hidden
dimension 32, two attention heads, KVQ 4, code quantization CQ 45, and batch 4.
Attention, embeddings and the output head use identical initial parameters for a
given seed. FFN weights use the same integer initialization rule. A stable seed
per parameter name prevents a width change from changing unrelated weights.

| Condition | Branch width F | FFN iterations | Dense FFN forward MACs/token | Relative to loop budget |
| --- | ---: | ---: | ---: | ---: |
| current / loop1 | 16 | 1 | 9,216 | 1.0000 |
| loop2 | 16 | 2 | 18,432 | 1.0000 |
| wide2 | 23 | 1 | 18,400 | 0.9983 |
| loop4 | 16 | 4 | 36,864 | 1.0000 |
| wide4 | 33 | 1 | 36,960 | 1.0026 |

Matching uses `K * D * (F² + 2F)`, counting both code projection and cube matrix
multiplication. The wider control is a **triadic FFN**, not SwiGLU. This is an
approximate dense forward-MAC match, not a match of total transformer operations,
backward operations, normalization, quantization, memory traffic, or latency.
Looping keeps parameter count fixed but adds activation tapes. Widening adds
parameters and optimizer state. The report includes measured training time,
forward latency and process peak RSS as separate quantities.

Every condition trains all model weights end to end from scratch for the same
number of updates and sees identical
training batches for its seed. Seeds are 0, 1 and 2. Runs execute serially in
separate CPU processes; their order rotates across seeds. No best checkpoint or
best seed is selected. These runs used an Apple M4 Pro CPU. Timing is local wall
time on a shared machine, not an exclusive-machine hardware benchmark. Timings
measure the NumPy integer reference, not compiled Tern kernels. RSS includes Python, NumPy, datasets,
evaluation and allocator high-water marks. `optimizer_state_array_bytes` in the
raw JSON includes **both parameters and optimizer/checkpoint arrays**, excludes
activation tapes and Python overhead, and is not packed-weight storage. Parameter
counts count master weight/gain elements, excluding per-row scales and optimizer
state.

### Arithmetic

Initialization, forward, loss computation, backward and SRM updates use integer
arithmetic. RoPE tables use the reference's integer path. Floating point is used
only for displaying losses, timing summaries and post-training RMS diagnostics.
This is **not a claim of ternary-only weights**: the reference has int16 master
weights, int8 forward weights, fixed-point gains and scales, and integer
accumulators. It does not load Torch, MLX, or a GPU backend.

### Tasks

* **Text:** 2,000 updates; 32 byte positions per sample; 256,000 supervised
  next-byte targets per run. Training reads the first 4 MiB of the existing
  `TinyStoriesV2-GPT4-train.txt`. Evaluation uses 256 fixed length-32 windows from
  the first 256 KiB of the separate validation file, for 8,192 scored targets.
  JSON records hashes of the consumed prefixes, not of the entire corpus.
* **Boolean composition:** 4,000 updates; 1,536 unique balanced training prompts
  with expression depths 1–3, 384 disjoint test prompts at depths 1–3, and 256
  disjoint depth-4 prompts. A prompt supplies eight variable values and a fully
  parenthesized expression using AND, OR and XOR. Only the final `0`/`1` answer
  is supervised: 16,000 targets per run, versus 1,152,000 computed input token
  positions. Batches use a fixed length of 72, padding after the prompt with
  masked targets; causal attention prevents padding from influencing the answer.
  Splits are disjoint by complete prompt, not by expression template. Each depth
  is label-balanced. Accuracy uses the unconstrained argmax over all 256 bytes;
  always answering `0` scores 50%. Depth 4 also moves the answer to a later
  position than any supervised training answer, so this tests joint depth and
  length extrapolation, not depth alone. This is a composition probe, not a
  tool-use benchmark.

The report also fits a post-run diagnostic baseline using only the root operator
and training-label counts. It ignores variable values and nested subexpressions.
This reveals how much accuracy a structural shortcut can achieve; above-50%
accuracy alone is not evidence that a model learned the evaluation algorithm.

The same hyperparameters are used across variants: default integer SRM, learning
rate 8,589,935 in Q32 (about 0.002), 20 warmup updates, and the reference learning
rate schedule and gradient clipping. The test does not tune each architecture's
learning rate, initialization, or residual scale separately.

## Reproduce

Use the repo's environment with NumPy and pytest. The text files must already
exist in `DATA`; the experiment does not download or alter them.

```sh
TERN_NO_GPU=1 TERN_DEVICE=cpu python -m pytest -q -n0 \
  tests/test_looped_triadic_ffn.py \
  tests/test_hybrid_int.py::test_interpreter_matches_reference

TERN_NO_GPU=1 TERN_DEVICE=cpu python -m triadic.looped_ffn_suite \
  --data /path/to/data --out build/looped-ffn-integer-v1 --tasks text boolean

python -m triadic.looped_ffn_report \
  --runs build/looped-ffn-integer-v1 \
  --out docs/results/looped_triadic_ffn --tasks text boolean
```

The suite refuses to mix different protocols and checks identical training batch
hashes and dataset metadata across conditions. Individual runs refuse to overwrite
results. The suite can resume existing results under the same protocol. For a
small execution check, use `--text-steps 8 --boolean-steps 8 --seeds 0` and a fresh
output directory; such a check says nothing about learning quality.
The default task is text; `--tasks text boolean` also runs the separate composition
probe used here. One incomplete Boolean run was restarted from its original seed
after an interruption; completed runs were retained and hyperparameters unchanged.

The legacy parity fixture was generated with the unmodified reference at commit
`931f2822`; it records three training steps and complete-state hashes for triadic,
SwiGLU, code gating and LoRA configurations. It guards the extraction of the FFN
methods from the original trainer. The recurrence tests compare an explicit
unroll and reverse traversal, check summed shared gradients, and independently
parse the Boolean labels.

Recorded CPU checks: **38 passed** across the 12 new recurrence/parity checks,
the existing Tern interpreter comparison, `tests/test_bilinear.py`, and
`tests/test_hybrid_latent_bwd.py`. No GPU tests were run for this experiment.

## Results

See [the recorded comparison](results/looped_triadic_ffn/README.md). The raw JSON
contains every seed, initial and final held-out scores, training loss history,
batch and final-state hashes, saturation counts, and per-iteration residual
diagnostics. These measurements support conclusions about this small integer
setup only. A larger trained model, repeated attention, other initialization or
scaling, and different data budgets require separate experiments.
