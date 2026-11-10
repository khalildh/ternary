# Compiled division, square root and normalization in the recurrent model

This lowers arithmetic in the [single recurrent graph](tfs_recurrent_actor_toy.md)
without changing its learned checkpoint, actor controller, skill, phase schedule,
or recurrent state. Runtime division, integer square root and normalization are
implemented through exported ReGLU weights. The comparison is against the prior
recurrent graph, not against a newly trained model.

## What is compiled

`examples/wire/arithmetic_net.tern` exports arithmetic programs whose coefficients
are all -1 or +1; constants are fixed activation cells, following the existing
wire representation. The programs use affine sums and `left * ReLU(gate)`.

- **Signed floor division:** extract the numerator's magnitude bits, run a fixed
  restoring-division circuit, then construct the signed quotient and remainder.
  Negative operands match Python/NumPy floor division, including the remainder's
  sign. The full circuit has 1,183 operations and 3,153 nonzero trits. Small
  quotient variants use bounded compare/subtract stages where the caller can
  establish the quotient and intermediate-product bounds.
- **Integer square root:** a fixed 32-stage restoring root circuit processes pairs
  of radicand bits. It returns both `floor(sqrt(x))` and the exact remainder,
  using 889 operations and 2,381 trits. It does not call Newton iteration or a
  square-root kernel.
- **Normalization:** the opaque normalization node is expanded into gain and
  saturation circuits, row reductions, a compiled shift-selection circuit,
  compiled division, compiled square root, reciprocal scaling and code rounding.
  This reproduces the reference's epsilon, rounding and asymmetric int32
  saturation exactly. It does not learn a numerical approximation.

The lowering also opens the helper operations that previously hid the same
arithmetic: absmax quantization, K/V quantization, FFN code normalization,
attention probabilities, and exponential range reduction. The exponential keeps
exactly the reference's existing integer polynomial; this does not replace it
with the mathematical real exponential. The FFN cube's dimension-dependent
square root is folded into a compile-time constant.

The lowered graph contains none of the previous `div`, `norm`, `quant`,
`levels`, `codes`, `probabilities`, `iexp`, or `cube` opcodes. Each used arithmetic
network's weights and routing arrays are embedded in the saved graph artifact;
execution does not load the source circuit directories or run an exporter.

## What the CPU evaluates

A small generic C evaluator (`tfs/reglu_cpu.c`) executes sparse affine/ReGLU
weight programs. It has no division, square-root, normalization or model
algorithms. It only binds features, accumulates weighted terms, applies ReLU,
multiplies, and returns selected wires. Signed arithmetic is checked; overflow
raises an error instead of wrapping or invoking C undefined behavior.

The recurrent executor invokes that generic operator using the embedded weights.
Matrix products, tensor reductions, activations, routing and rounding/bit shifts
remain numerical primitives. The whole model has not been lowered to a single
scalar ReGLU opcode. In particular, this is not a claim that physical arithmetic
or the generic evaluator has disappeared. Arithmetic circuits execute checked
int64 operations. The unchanged model linear backend can still use float64 BLAS
when its bounds guarantee exact integer products; this is not a claim that every
physical instruction in the whole model uses integer arithmetic.

The ordinary model's six microticks per token are unchanged. All 42 recurrent
tensors retain the same shapes and dtypes. Actor isolation, the mid-layer skill
port, stopping and mid-forward fault absorption therefore have direct old/new
state comparisons.

## Exactness domains

These bounds are part of the implementation, not assumptions of infinite
precision:

- General division supports signed magnitudes at most `INT64_MAX`. The singular
  signed value `INT64_MIN` is outside this magnitude representation and is
  rejected by checked arithmetic. A zero denominator produces `valid=0` and
  zero quotient/remainder at the circuit's public output.
- Integer square root accepts nonnegative values through `INT64_MAX`.
- Normalization is bounded to int32 residuals and gains and `D0=128`. The FFN code
  width is eight with `CQ<=127`; the current checkpoint uses 127. The lowering
  rejects unsupported norm/code dimensions.
- Small division circuits require a bounded magnitude quotient and safe trial
  denominator products. For example, attention probabilities are at most 32768
  with `PBITS=15`, so they use a 16-bit quotient circuit. K/V levels divided by
  their own scales are bounded to -4..4. Other divisions retain the general
  63-bit circuit.

The circuit construction deliberately avoids overflowing coefficient ladders.
Scaling uses constant activation cells with trit weights. Comparators are chosen
so they remain valid at `INT64_MAX`, and signed outputs avoid intermediates such
as twice a maximum-width quotient. The native evaluator checks intermediate
sums and products as well as final results.

## Validation

Primitive tests cover all 65,536 pairs of 8-bit signed numerator/denominator
values, including zero denominators; signed 63-bit boundaries and 12,000 random
full-width pairs; all square-root inputs from 0 through 65,535; square boundaries
up to the signed-64 limit; and 12,000 random radicands. Normalization tests cover
379 rows of width 128, including zeros, sparse rows, rounding boundaries,
saturation extremes and random full-range int32 residuals/gains. Quantization,
K/V levels, attention probabilities and exponential range reduction have direct
reference comparisons too.

Integration checks compare token/control/logit records, skill events, every
recurrent tensor, and block residuals. One dependent conversation in each mode
compares all 42 tensors at **every microtick**, including the live skill. Tests
also cover budget exhaustion, malformed forced input, mid-forward faults, and
frozen state after stopping. The lowered artifact executes with all old target
arithmetic opcodes and their underlying numerical helper functions replaced by
failing stubs.

Native Tern and interpreted exporters must produce byte-identical output for
all 13 arithmetic variants (286 files). Tests also inspect all exported
coefficients to require ternary weights.

## CPU comparison results

The unchanged trained checkpoint produced **968/968 exact old/new matches**:
all token/control/logit records, skill events, and all 42 final recurrent tensors.
Both inline and token modes retained **424/424 correct in-range tasks** and the
existing **0/60 out-of-range nested-task result**. No training was performed.

All **64/64** skill-result interventions preserved the changed child operand and
final answer. Disabling the skill produced **0/16** correct answers, with exact
old/new parity. After halting, both modes preserved every state byte through 17
additional microticks. The recurrent state remains **195,600 bytes**. The inline
graph grew from 606 to 878 tensor nodes; token mode grew from 601 to 873.

Warm single-process CPU timing used 24 paired generations per mode, with
randomized old/new order, identical diagnostics, and construction excluded:

| Mode | Reference total | Compiled arithmetic total | Compiled / reference |
| --- | ---: | ---: | ---: |
| inline | 24.159 s | 60.710 s | 2.51× |
| token | 25.142 s | 55.133 s | 2.19× |

The compiled version is slower on this CPU. The sparse ReGLU programs perform
many checked operations to reproduce arithmetic previously supplied by native
numerical helpers. These results establish exact execution through compiled
arithmetic weights, not a speed improvement or a GPU performance claim. Timing
samples include ordinary system noise; raw samples and system load are retained.

Evidence: [full report](results/recurrent_arithmetic_cpu/report.json),
[all held-out cases](results/recurrent_arithmetic_cpu/episodes.jsonl),
[selected traces](results/recurrent_arithmetic_cpu/traces.jsonl), and
[evaluator log](results/recurrent_arithmetic_cpu/evaluation.log).

The combined arithmetic/recurrent-actor/compiled-clock/actor-midlayer/mid-skill/region
regression suite passed **42 tests** ([log](results/recurrent_arithmetic_cpu/regression-tests.log)).
A separate run without saved arithmetic or model artifacts passed **9 tests**,
including native export and fresh graph construction
([log](results/recurrent_arithmetic_cpu/default-fixture-tests.log)). Neither run
skipped tests. The initial trained-fixture arithmetic run also passed
[9 tests](results/recurrent_arithmetic_cpu/tests.log).

The reference is recurrent-graph commit
`03691e2d60fb3a49f0fc98fccee7d731bd00f824` ([PR #379](https://github.com/khalildh/ternary/pull/379)).
The report pins checkpoint SHA-256
`1d8e9ace2a7e405e4c331d5ee22e2d412976f4218da08252bcbd625532974b9d`,
the dataset manifest, and both versions' graph artifacts. The learned checkpoint
and generated binary graph artifacts are not duplicated in this change.

## Reproduce

First obtain the baseline artifacts using the
[recurrent-graph evaluator](tfs_recurrent_actor_toy.md). Set `RECURRENT_BASE` to
its output directory, and `ACTOR_DATA` to the original actor dataset directory.
Then, from the repository root:

```sh
export TERN_DEVICE=cpu TERN_NO_GPU=1 TERN_THREADS=2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python -m tfs.recurrent_arithmetic_eval \
  --base "$RECURRENT_BASE" --data "$ACTOR_DATA" \
  --out build/recurrent_arithmetic/evaluation --workers 2
TERN_ARITHMETIC_NETS=build/recurrent_arithmetic/evaluation/arithmetic \
  TERN_RECURRENT_BASE="$RECURRENT_BASE" \
  python -m pytest -n0 -q -rs tests/test_recurrent_arithmetic.py
```

`--circuits` can reuse an existing arithmetic export. The generic CPU library is
built with clang on first use and cached by its source hash under `build/`.
Two independent CPU workers may perform the held-out corpus checks. Their
recorded per-episode times are diagnostic, not the performance benchmark. The
worker pool closes before warm paired timing, which runs in one process with
randomized old/new order and equal diagnostics. No GPU or training is involved.
