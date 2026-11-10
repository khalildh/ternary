# Packed recurrent ReGLU on Metal

This adds an Apple Metal executor for the exact packed weight archives from
[PR #383](https://github.com/khalildh/ternary/pull/383). The checkpoint, scalar
gates, coefficients, actor schedule and state ABI are unchanged. No retraining,
float conversion or new weight files are needed.

## Execution

`MetalPackedNetwork` loads the same archive as `PackedNetwork`. Connections stay
uint32 and nonzero coefficients stay one-bit signs. Initial constants and
activations remain int64. The existing Python loader validates the artifact;
the native host adapter builds a static dependency schedule from its connections.
It does not execute any numerical gates or model/actor/skill algorithms.

On the GPU, each recurrent microtick:

1. Clears the persistent activation bank and overflow status.
2. Scatters the fixed constants, then the input state, with a barrier between
   them so inputs take precedence if they share addresses.
3. Executes the sparse affine/ReGLU gates in dependency order.
4. Gathers outputs into the original state/observer ABI.

The CPU copies fixed-ABI inputs/outputs, submits the Metal command buffer and
waits for completion. It also drives the same repeated microticks as the CPU
version. Actor selection, routing, skill computation, numerical operations and
state updates remain operations of the compiled graph executed on the GPU.
There is no CPU gate fallback. Missing Metal, disabled GPU use, shader failure or
command failure raises an error.

### Scheduling and synchronization

The inline graph has 5,908,241 gates and **12,414 dependency levels**. Loading
computes each output's depth in one pass over the original topological order,
then groups row IDs by depth. This adds about 23.7 MB of uint32 scheduling data;
it does not expand the packed coefficients or indices to int64.

Wide levels dispatch gates across GPU threadgroups. Consecutive levels containing
at most 512 gates run in one threadgroup with up to 256 lanes. That group loops
over its levels and uses a device-memory threadgroup barrier after each one.
This avoids a separate command dispatch for every narrow level. Kernel dispatches
are separated by Metal buffer barriers. Work within each affine sum retains its
original edge order, which matters for checked overflow.

This follows Apple's [Metal synchronization guidance](https://developer.apple.com/documentation/apple-silicon/porting-your-metal-code-to-apple-silicon).
The algorithm uses a single threadgroup only where that group owns the entire
level range; it never treats a threadgroup barrier as a device-wide barrier.

### Integer semantics

The shader implements checked signed negation and addition through unsigned bit
patterns, avoiding undefined signed overflow. Its checked product computes the
full unsigned 128-bit magnitude using 32-bit limbs and checks the signed int64
bound. No floating-point arithmetic is used for gate results. Negative gates
are clamped by ReLU as in the CPU implementation. Overflow is recorded atomically
and raises `ArithmeticError` after GPU completion.

The wrapper owns persistent shared Metal buffers, serializes access to them,
supports explicit `close()`/context management, and releases resources on
finalization. It retains the original host packed arrays as well as Metal copies.
GPU execution therefore does not imply lower process RAM than the packed CPU
executor. The inline Metal allocations total 211,887,964 bytes, in addition to
the host packed arrays and other process allocations.

## Validation and benchmark design

Nine real-Metal tests passed with no skips. They check wide/narrow dependency
transitions, late independent gates, concurrent calls, signed int64 boundaries
and randomized overflow cases, explicit GPU disabling, invalid artifacts and
resource closure. Complete dependent conversations in both modes compare every
state and observer scalar at every microtick, before dtype narrowing, for
ordinary and changed skill results. They also check halted state freezing,
budget exhaustion, a mid-forward fault and the disabled-skill control.

A separate test disables CPU gate execution and unpacking helpers, then runs
the actual packed network on Metal. Native telemetry records the Apple device,
completed command-buffer count and GPU timestamps. The full-conversation
benchmark checks that each recurrent tick submits one GPU command buffer.

The timing baseline is `PackedNetwork` from PR #383 at commit
`c75cc26e2fdbaef3e0c32d20e9a8b50616ddecdf`, using the same archives. The evaluator
selects the last held-out case in each of seven families and tests both modes.
Each of those 14 distinct case/mode pairs runs twice, with execution order
reversed: **28 timed pairs**. This is not the complete 968-pair held-out corpus.

Both backends use identical diagnostic adapters. Timing covers full warm
conversations and includes GPU command encoding, submission, waits and state
copies. Loading, schedule construction, shader compilation and adapter
construction are excluded. Each pair compares token/control/logit records,
skill events and every final state tensor, and checks forbidden attention is
zero. Fresh-process RAM probes separately run two inline conversations per
backend.

This is a shared M4 Pro workstation with other model evaluation/CPU work active.
The measurements are not an idle-machine or exclusive-GPU benchmark. Backend
order is counterbalanced and raw timing records are retained.

## Results

All **28/28 paired conversations matched exactly**. Both versions retained
6/6 correct distinct in-range cases per mode and the same 0/1 out-of-range
result, each tested twice. There is no change in task accuracy.

| Mode, 14 timed conversations each | Packed CPU total | Packed GPU total | GPU / CPU time |
| --- | ---: | ---: | ---: |
| Inline skill | 93.514 s | 136.252 s | 1.46× |
| Token-boundary skill | 101.097 s | 139.768 s | 1.38× |

The GPU took **45.7% longer** for inline and **38.3% longer** for token-boundary
execution. The port establishes exact GPU execution, not a speed improvement.
The graph's long dependency chain restricts available parallelism and requires
synchronization between levels. Fusing narrow levels reduces dispatch overhead,
but this remains a scalar gate executor, not an optimized dense matrix kernel.
These structural costs and shared-machine contention are not separately
isolated by this benchmark.

Fresh-process peak RSS was **263,782,400 bytes on CPU** versus **451,936,256
bytes on GPU** for two inline conversations. The GPU version retains host
packed arrays, Metal copies, a scheduling index and persistent activation/state
buffers. It never expands coefficients or connections to the former int64
program. Persistent Metal buffers account for 211,887,964 bytes; they are only
part of the GPU process's total memory.

The nine GPU tests passed with no skips. The standalone GPU CLI also produced
the expected ordinary and changed-result answers, with 313 actual Metal
submissions per conversation and no CPU fallback.

Evidence: [report](results/packed_reglu_gpu/report.json),
[all paired timings](results/packed_reglu_gpu/pairs.jsonl),
[hardware and source hashes](results/packed_reglu_gpu/environment.json),
[test log](results/packed_reglu_gpu/tests.log),
[CLI log](results/packed_reglu_gpu/cli.log), and
[evaluation log](results/packed_reglu_gpu/evaluation.log).
The separate `memory-cpu.json` and `memory-gpu.json` files retain RAM probes.

## Run and reproduce

Requires an Apple Metal device, macOS with Metal 3.1 support, clang, Python 3.11+
and NumPy. From the checkout root:

```sh
unset TERN_NO_GPU
export TERN_DEVICE=cpu TERN_THREADS=2
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python -m tfs.packed_reglu_gpu examples/weights/recurrent_reglu/inline.npz
python -m tfs.packed_reglu_gpu examples/weights/recurrent_reglu/inline.npz --delta 1
python -m pytest -n0 -q -rs tests/test_packed_reglu_gpu.py
python -m tfs.packed_reglu_gpu_eval --out build/packed_gpu_comparison
```

`TERN_DEVICE=cpu` keeps unrelated reference helpers on CPU; explicitly selecting
`MetalPackedNetwork` executes its numerical work on Metal regardless of that
default. `TERN_NO_GPU=1` is an explicit prohibition and is respected. There is
no requirement to run training, regenerate the weights, or download another
checkpoint.

Scope: the existing bounded four-block width-128 toy, depth-2 serial actors,
a 160-token cache and one addition skill. This does not test the production
language model or its entire skill set.
