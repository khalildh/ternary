# Fully lowered recurrent ReGLU actor toy

This extends the [compiled arithmetic graph](tfs_recurrent_arithmetic_toy.md)
from [PR #381](https://github.com/khalildh/ternary/pull/381). It compiles the
remaining tensor operations and routing into one scalar ReGLU network. The
learned checkpoint, actor rules, skill, six-phase schedule, and numerical results
are preserved; no training is performed.

## What is exported

The artifact has ten flat integer arrays describing sparse weighted forms,
constant activation cells, input/output wire addresses, and a sequence of gates:

```
v[output] = sum(left_weights * left_activations)
            * ReLU(sum(gate_weights * gate_activations))
```

Every nonzero edge coefficient is `-1` or `+1`; omitted edges are zero. Fixed
integer constants, including learned parameter values, can occupy constant
activation cells. Thus ternary coefficients do not mean that every stored
constant or activation is restricted to three values.

There is one executable operation type. There are no executable tensor
opcodes, model/actor callbacks, or calls to arithmetic subnetworks. The metadata
retains source-op counts for provenance, but those names do not dispatch work.
The arithmetic networks from the previous version are expanded into this same
scalar program.

The compiler resolves the remaining operations as follows:

| Source operation | Compiled representation |
| --- | --- |
| Reshape, transpose, slice, concatenate, static gather | Fixed wire aliases/connections |
| Sum and matrix/contraction reductions | Sparse affine forms |
| Products of two changing values | Signed products constructed from ReGLU gates |
| Maximum, sign, absolute value, clipping | Affine/ReLU identities |
| Dynamic selection and state/cache writes | Compiled selectors and gated values |
| Rounded and floor shifts | Fixed comparison/subtraction arithmetic circuits |
| Narrow signed integer casts | Compiled modular arithmetic |
| Variable exponential shift | Compiled shift selection and division weights |

The learned transformer matrices themselves participate in these scalar
operations. Execution no longer calls NumPy/BLAS matrix multiplication or an
`einsum` implementation. All gate arithmetic uses checked int64 operations.

## Recurrence and physical execution

`Network.step(flat_state)` invokes the generic scalar evaluator once. The first
state-sized prefix of its output is already in the next input's order:

```python
for _ in range(number_of_ticks):
    output = network.step(state)
    state = output[:state_size]
```

This loop has no actor selection, model-layer dispatch, attention routing,
cache-update algorithm, or numerical helper. Those rules are in the network.
The six original microticks per token remain: begin, four blocks, finish.

The host still supplies storage, binds fixed input/output addresses, executes
affine/ReGLU gates, and advances time by invoking the network again. These are
physical execution requirements. A network does not execute without hardware.
Files, sockets, TLS, or additional skills are not introduced by this experiment.

A separate adapter labels and packs/unpacks the 42 state tensors so the existing
observability harness can inspect them. The raw feedback tests bypass that
adapter and compare values before any dtype conversion. The state values stay
identical, but the uniform raw feedback vector stores every scalar as int64;
this expands storage compared with the old packed int8/int32 cache tensors.

## Compiler and numerical bounds

`tfs/lower_reglu.py` resolves the tensor graph at compile time.
`tfs/flat_reglu.py` builds sparse scalar forms, folds constants, shares repeated
forms within batches, and removes gates that cannot affect outputs or observers.
It serializes `weights.npz`, `initial.npz`, and `network.json`. The loader checks
array formats, sparse offsets, wire ranges, ternary coefficients, and causal
single-assignment wiring before calling native code.

The generic C evaluator is the same `tfs/reglu_cpu.c` used by the previous
arithmetic version. It performs weighted sums, ReLU and multiplication; it has
no numerical-algorithm or tensor-operation dispatcher. Overflow raises an error.

This is a compiler for the existing bounded toy: width 128, four blocks, depth-2
serial actors, a 160-token cache, and one addition skill. Its source arithmetic
bounds still apply. Signed-magnitude arithmetic excludes `INT64_MIN`; rounded
shift additions and expanded affine/product intermediates must fit int64.
These are guarantees for the bounded toy, not an arbitrary-precision implementation.

Narrowing casts are real modular circuits. For the source graph's cache-write
muxes, the compiler moves the cast before broadcast: a compiled 0/1 phase/slot
enable selects either the retained old value or the narrowed new value. This
uses the existing one-hot enable invariant; it does not substitute saturation
or assume every arbitrary integer selector is boolean.

## Validation

Primitive tests compare signed rounding/floor shifts and int8/int32 modular
casts across boundaries and random wide integers. Tensor tests compare matrix
products, sums, maxima, selection, repeated gathers, transpose and casts against
the reference, including save/load round trips. Invalid sparse programs must
fail before native evaluation.

Integration tests for the complete toy compare all 42 recurrent state tensors and every
observer at **every microtick** of a dependent conversation in both modes.
They use the raw flat feedback vector, so packing or narrowing in the adapter
cannot conceal a discrepancy. They also check budget exhaustion, mid-forward
faults, frozen state after halt, and ternary edge coefficients.

Another complete conversation executes with every old tensor-dispatch entry and
NumPy matrix/contraction functions replaced by failing stubs. This establishes
that the flattened runtime does not secretly delegate tensor work to the old
implementation.

The held-out evaluator reports its sampling explicitly. `--per-family 16`
selects 16 evenly spaced cases from each of seven families, including both
endpoints, and tests both modes: 224 paired comparisons. `--per-family 0` runs
all 968 available pairs. Every case compares token/control/logit records, skill
events, and all final state tensors. The evaluator also checks changed skill
results, disabled-skill controls, and state freezing after halt.

Corpus comparisons can use two CPU workers. Their per-case wall times are
diagnostic only. The pool closes before warm paired timing in a single process,
with randomized old/new order, identical diagnostics, and construction excluded.

## CPU results

**224/224 sampled old/new comparisons matched exactly.** This is 16 evenly spaced
cases per family, across seven families and two modes, from 968 available pairs.
Each mode retained **96/96 correct sampled in-range tasks** and the same **0/16
sampled out-of-range result**. This run does not establish parity for the other
744 held-out pairs. Selected indices are recorded in the report; the evaluator
can run the entire corpus with `--per-family 0`.

All **32/32** changed-result interventions preserved the altered child operand
and final answer. The disabled-skill control scored **0/8**, with exact old/new
parity. Both modes retained every state value through 17 additional ticks after
halt.

The inline network has **5,908,241 scalar gates**,
**15,593,046 nonzero ternary edge coefficients**, and
**6,091,150 activation wires**. Its uncompressed program arrays occupy
**422.24 MiB**, including wiring and initial activation cells. The raw int64
feedback state is **1,362,960 bytes**, compared with **195,600
bytes** for the typed state tensors used by the inspection adapter/reference.
These storage costs are part of this prototype.

Warm CPU timing used eight paired generations per mode, in randomized old/new
order, after the corpus workers had exited:

| Mode | Arithmetic graph total | Flat ReGLU total | Flat / reference |
| --- | ---: | ---: | ---: |
| inline | 19.929 s | 61.621 s | 3.09× |
| token | 18.457 s | 67.635 s | 3.66× |

This implementation is slower on CPU. It expands optimized tensor kernels and
compact arithmetic calls into millions of checked scalar gates and explicit
routing connections. The result demonstrates exact lowering; it does not show
a speed advantage. Raw timings and system load are retained for inspection.

The trained-artifact test run passed **7 tests**, and a separate **7-test** run
rebuilt fresh arithmetic graphs and flat networks without saved model artifacts.
Neither run skipped tests.

Evidence: [report](results/flat_reglu_cpu/report.json),
[all sampled cases](results/flat_reglu_cpu/episodes.jsonl),
[selected traces](results/flat_reglu_cpu/traces.jsonl),
[evaluation log](results/flat_reglu_cpu/evaluation.log),
[trained-fixture tests](results/flat_reglu_cpu/tests.log), and
[fresh-fixture tests](results/flat_reglu_cpu/fresh-fixture-tests.log).

The reference is commit `e272bfce616ef912b66cd5faf940711ab82aa620` (PR #381).
The unchanged checkpoint SHA-256 is
`1d8e9ace2a7e405e4c331d5ee22e2d412976f4218da08252bcbd625532974b9d`.
The report also pins the dataset and both sets of graph artifacts. Generated
binary weights/checkpoints are not duplicated in this PR.

## Reproduce

Obtain the arithmetic graph and its circuit exports using the
[previous evaluator](tfs_recurrent_arithmetic_toy.md). Set `ARITHMETIC_BASE` to
its graph output directory, `ARITHMETIC_NETS` to its arithmetic circuit directory,
and `ACTOR_DATA` to the unchanged actor dataset directory. From the repo root:

```sh
export TERN_DEVICE=cpu TERN_NO_GPU=1 TERN_THREADS=2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python -m tfs.flat_reglu_eval \
  --base "$ARITHMETIC_BASE" --circuits "$ARITHMETIC_NETS" \
  --data "$ACTOR_DATA" --out build/flat_reglu \
  --workers 2 --per-family 16
TERN_FLAT_BASE="$ARITHMETIC_BASE" \
  TERN_FLAT_NETS=build/flat_reglu/networks \
  python -m pytest -n0 -q -rs tests/test_flat_reglu.py
```

`--nets` reuses previously compiled flat artifacts. With neither test artifact
variable set, the tests generate a fresh random four-block fixture and compile
its networks. This is separate from the fixed trained-checkpoint comparison.
The native scalar evaluator requires clang on first use. No GPU is used.
