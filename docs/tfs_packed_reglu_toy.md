# Packed recurrent ReGLU execution

This adds lossless compression and a CPU executor for the
[fully lowered recurrent toy](tfs_flat_reglu_toy.md) from
[PR #382](https://github.com/khalildh/ternary/pull/382). The actual inline,
token-boundary and disabled-skill archives are committed under
[`examples/weights/recurrent_reglu`](../examples/weights/recurrent_reglu).
They preserve the checkpoint, gates, state, actor schedule, and numerical
behavior. No training or quantization is performed.

## Stored representation

The stable `packed-recurrent-reglu-v1` format uses:

* uint32 wire addresses and sparse row offsets, checked before narrowing;
* one little-endian sign bit per nonzero edge (`0` means +1, `1` means -1);
* omitted zero edges, as in the original sparse network;
* sparse uint32 addresses and int64 values for constant activation cells;
* sparse initial recurrent state plus JSON port-layout and provenance metadata.

All three archives round-trip exactly to every original program and initial-state
array. Each archive includes its executable wiring and initial state. No separate
checkpoint is needed to run it. The manifest pins both the archive and the
decoded program with SHA-256; its checkpoint hash is unchanged from PR #382.

| Inline model storage | Bytes | Decimal MB |
| --- | ---: | ---: |
| Original program arrays | 442,752,712 | 442.75 |
| Resident packed arrays, including metadata/state | 136,745,556 | 136.75 |
| ZIP archive | 38,679,082 | 38.68 |
| Activation workspace per step | 48,729,200 | 48.73 |

Packed arrays are 69.1% smaller than the original arrays. ZIP decompression
happens once when loading; the resulting arrays stay packed during execution.
Activations, recurrent feedback and checked numerical arithmetic still use
int64. Learned constants can also be int64: ternary edge coefficients do not
mean every stored value has only three possible values.

## Direct execution

`PackedNetwork.step(flat_state)` calls `tfs/packed_reglu_cpu.c`. The kernel reads
the uint32 connections and extracts each sign bit while evaluating the same
ordered affine/ReGLU gates as the original C kernel. It initializes constant
cells sparsely and gathers the same output wires. It does not expand signs to
int64 coefficients or wiring to int64 indices. No tensor, actor, skill or
arithmetic-algorithm dispatcher is introduced.

The packed kernel also replaces coefficient multiplication with checked
negation where the sign is negative and initializes constant cells sparsely.
The speed comparison therefore measures this complete packed executor,
including those changes, rather than attributing every difference solely to
smaller arrays. Both kernels evaluate gates serially on the CPU.

The loader validates array dtypes, shapes, wire bounds, causal references,
sparse offsets, sign padding, initial state and port layout before native
execution. Checked negation, sum and multiplication preserve overflow errors.
The only explicit conversion back to the original program is the separate
`unpack` utility, for reference/debug use.

The host still provides storage, physical gate execution and repeated network
invocations. The graph retains the existing six microticks per token, including
four transformer blocks and its compiled scheduling/control logic. Compression
does not change the computation boundary.

## Validation and measurement

The tests cover byte-boundary sign decoding, random signed inputs, lossless
save/load, malformed artifacts, uint32 overflow rejection and checked int64
overflow. Complete inline and token-boundary dependent conversations compare
every output value at every microtick, before state dtype narrowing. Those
tests also change the skill result, verify frozen halted state, and exercise
budget exhaustion, a mid-forward fault and the disabled-skill control. A test
replaces the old Network constructor and sign expansion helpers with failing
stubs, then runs the packed network successfully.

The benchmark selects the first and last held-out case in each of seven task
families, in both modes: 14 distinct cases and 28 distinct case/mode pairs.
Each pair runs twice, once with each executor first. Seed 8403 randomizes case
order. This gives 56 timed pairs; it is not a test of all 968 held-out pairs.
Each pair checks token/control/logit records, skill events and every final state
tensor for exact equality and checks forbidden attention remains zero.

The reference is the original unpacked PR #382 export, with its decoded program
digest verified against the manifest. Both formats use identical diagnostic
adapters and inputs. Loading, validation, compilation and adapter construction
are excluded from timing. The benchmark itself is sequential with no parallel
corpus/test workers. This was a shared workstation with an unrelated model
evaluation active, so the wall times are not measurements on an idle dedicated
machine. Counterbalancing reduces order bias but does not remove system noise.

RAM is measured separately in four fresh processes: each format in each mode.
Each loads one network and completes two identical conversations. The report
records baseline, loaded and post-execution RSS, and process high-water RSS.
Those memory-probe times are not used for the CPU speed comparison.

## CPU results

On an Apple M4 Pro with 24 GiB RAM, all **56/56 paired executions matched
exactly**. Both modes retained 12/12 correct distinct in-range tasks and the
same 0/2 out-of-range results, each tested twice. This demonstrates preservation
of existing behavior, not improved task accuracy.

| Mode (28 timed generations each) | Current unpacked total | Packed total | Throughput ratio | Time reduction |
| --- | ---: | ---: | ---: | ---: |
| Inline skill | 264.475 s | 177.098 s | 1.49× | 33.0% |
| Token-boundary skill | 278.538 s | 169.264 s | 1.65× | 39.2% |

The ratio divides total reference time by total packed time for the same
workload. These are warm full-conversation measurements, not load times or
isolated gate timings. They compare against the unpacked flat ReGLU version
from PR #382, not the earlier tensor executor.

| Mode | Unpacked peak RSS | Packed peak RSS | Reduction |
| --- | ---: | ---: | ---: |
| Inline | 618,987,520 bytes | 269,533,184 bytes | 56.5% |
| Token-boundary | 627,113,984 bytes | 270,794,752 bytes | 56.8% |

The original-export test run passed **21 tests** with no skips. The exact
artifact checks compare all three packed files to the independent original
exports; the execution tests include both skill modes and interventions.
The same **21 tests passed with no skips** using only committed archives, with
no original export directory configured. The command-line example also halted
with the expected ordinary and changed-result answers.

Evidence: [report](results/packed_reglu_cpu/report.json),
[all timed pairs](results/packed_reglu_cpu/pairs.jsonl),
[hardware/environment](results/packed_reglu_cpu/environment.json),
[evaluation log](results/packed_reglu_cpu/evaluation.log),
[original-export tests](results/packed_reglu_cpu/tests.log), and
[archive-only tests](results/packed_reglu_cpu/checkout-tests.log).
Separate `memory-*.json` files retain each RAM probe.

## Reproduce

The [weights README](../examples/weights/recurrent_reglu/README.md) provides
standalone execution and comparison commands. The original export used here is
from commit `55d0b2b255c039eb16904f6fbb0b93b1b703a0c1`. The checkpoint is
`1d8e9ace2a7e405e4c331d5ee22e2d412976f4218da08252bcbd625532974b9d`.

The scope remains the bounded CPU toy: four width-128 blocks, depth-2 serial
actors, a 160-token cache and one addition skill. These results do not measure
the production model, all skills, GPU throughput or unbounded computation.
