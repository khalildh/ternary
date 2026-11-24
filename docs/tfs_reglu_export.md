# Exact ReGLU-to-program export

`tfs.reglu_export` converts a validated packed ReGLU archive into standalone C
source. It exports the **entire** shipped inline recurrent toy: the learned
four-layer, width-128 transformer, its actor controller, mid-forward addition
skill, attention isolation, arithmetic circuits, routing and compiled clock.
There is no retraining or replacement of the learned model with a task oracle.

This is literal program extraction. It does not recover high-level concepts,
discover semantic rules, or turn learned language behavior into readable Python.
The program contains the same information as the network, expressed as native
instructions and constants instead of graph tables.

## Representation and execution

Each of the inline network's 5,908,241 gates becomes a fixed C statement. Small
affine forms share ordinary fixed-arity arithmetic functions; the wire addresses
are literal arguments at every call site, and each function has fixed signs.
Larger forms are emitted directly as checked arithmetic. Input scatter, initial
state, constants and output gather also become direct assignments.
Chunks with more than 16,000 emitted source lines are split into ordinary
functions at complete-gate boundaries, targeting 4,096 lines per function.
Splitting preserves gate order and keeps each affine accumulator within one
function.

```text
packed archive                       exported standalone directory
  causal gates + signs ──export──▶     src/gates_*.c: literal call sites
  wire addresses                      src/arithmetic.c: fixed arithmetic
  constants + initial state           src/{constants,inputs,outputs,initial}_*.c
  port ABI                            manifest.json: dimensions and provenance
                                            │ build.py (clang)
                                            ▼
                                      program.so + program.py
                                            │
                               recurrent state → tick → next state
```

The generated executable has **no graph tables, gate interpreter, weight archive
loader or tensor-operation dispatcher**. It needs native CPU arithmetic, memory
allocation and the platform C library. Its Python launcher uses only the standard
library; the repository's optional `ExportedNetwork` adapter uses NumPy solely
to match the existing test/benchmark interface. A host invocation loop still
advances recurrent ticks; the existing compiled phase and actor logic decide
what each tick does.

Both input and output ABI vectors are int64. The output starts with next-state
values, followed by observers. Standalone feedback casts bool/int8/int32 ports
exactly as the existing adapter does. Every tick starts with a zeroed wire bank,
then writes constants and inputs in the original order. Each gate checks signed
negation and addition in edge order, evaluates its left affine form before its
gate form, applies ReLU and checks the final product. A zero gate **does not
suppress overflow checks in the left form**. Output is committed only after all
gates succeed. Error categories match the packed CPU executor.

The equivalence argument is local: equal initial wire banks give equal inputs
to the first gate; equal ordered checked arithmetic produces either the same
first error or the same output wire; induction extends this to the remaining
gates and output gather. Applying the same state-port casts extends it to
recurrent ticks. This is the construction's argument, not a machine-checked
proof of the exporter or native compiler; the tests exercise its implementation.

The exporter validates the original archive before emitting code. The source
manifest pins the input archive, exporter and every generated file. The builder
checks those hashes and records the compiler, flags and library checksum. The
runtime checks the manifest/library identity. These checks detect accidental
artifact mixing; generated native programs must still come from trusted sources.

## Reproduce on CPU

From a checkout with the project dependencies and Clang installed:

```sh
export TERN_DEVICE=cpu TERN_NO_GPU=1
export TERN_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m tfs.reglu_weights inline
python -m tfs.reglu_export examples/weights/recurrent_reglu/inline.npz build/exact-inline
python build/exact-inline/build.py --jobs 8
python -m pytest -n0 -q tests/test_reglu_export.py
python -m tfs.reglu_export_eval \
  --source examples/weights/recurrent_reglu/inline.npz \
  --exported build/exact-inline \
  --out build/exact-inline-results
```

Export requires a fresh destination. Building is resumable: unchanged objects
are reused only when their source, header, compiler, flags and object hashes
match. Build parallelism defaults to two, with a maximum of eight jobs. The full
source is hundreds of megabytes, so compilation is a substantial one-time cost.
The builder uses `-O1 -fno-inline-functions` to keep that cost practical; the
existing packed C baselines use their production `-O3` configuration. Compile,
export and load times are separate from warm inference measurements.

To distribute the compiled program for the same platform, copy `program.py`,
`program.so`, `manifest.json` and `build.json`. It can run from an isolated
directory with site packages disabled:

```sh
python -I -S program.py --input state.bin --output result.bin --ticks 481 --until-stop
```

The binary files contain little-endian int64 values in manifest port order.
Without `--input`, the program uses its compiled initial state (which has a zero
token budget). Exported native libraries are platform-specific; rebuild the C
source for another supported platform.

## Validation and measurement

The small automated tests cover signed and long affine forms, empty sums,
duplicated edges, exact fault categories, checked negation before accumulation,
zero-gate overflow, state narrowing, artifact identity, and isolated execution
without NumPy, repository imports or a weight archive.

The full evaluation selects the first and last held-out case in all seven task
families. It compares the entire raw output vector **before dtype narrowing at
every microtick**, including all recurrent caches and observers. Additional
trajectories change a live skill result, provoke a mid-forward fault, exhaust
the token budget and check frozen stopped states. A full changed-result
conversation also runs through the isolated standard-library launcher.

The speed measurement runs 28 matched groups of three complete conversations:
14 distinct cases, two repetitions, randomized case order and executor order
reversed on the second repetition. The backends are packed full evaluation,
direct exported C, and the existing incremental packed executor. All use
identical `Run` diagnostics; construction and parity checks are outside the
timer. Every timed group checks token/control/logit records,
skill events, forbidden attention and the entire final state. Correctness against
the task teacher is reported separately: an exact exporter must preserve the
original toy's out-of-range failures too.

Each timed conversation records both wall time (`perf_counter`) and process CPU
time (`process_time`). The latter excludes time descheduled by the OS, but is
still affected by CPU frequency and memory contention. This was a shared Mac
with unrelated workloads active; neither measure establishes dedicated-machine
throughput. The report records load averages before and after timing.

The first external-drive run stopped with `SIGBUS / KERN_MEMORY_ERROR` after
five exact trajectories. Its instruction-fetch fault, code-page offset and
registers match the existing packed baseline; no numerical mismatch was
reported. The underlying OS/storage cause is not established. The complete
evaluation was restarted from an internal-disk snapshot containing identical
source packages, NumPy, archive and native binaries. The interrupted evidence
is retained separately under `aborted-external-drive-run/`; it is not mixed into
the completed benchmark. See the staging manifest for binary checksums.

Memory is measured in three separate fresh processes, each loading one backend and
running two complete conversations. Reports include baseline, loaded and final
RSS plus process high-water RSS. Executable instructions occupy memory: having
no resident graph arrays does not imply the model uses no RAM. Loaded RSS can
exclude code pages that have not yet executed; peak RSS includes load-validation
transients. Full packed evaluation and direct C use the same 48,729,200-byte
activation workspace.

## CPU results

On the 14-core Apple M4 Pro with 24 GiB RAM, macOS 26.1, one CPU thread per
executor, the eight exporter tests passed. All **19 full-network trajectories**
matched exactly over **4,689 microticks / 805,345,128 raw scalar comparisons**.
The isolated standard-library runner also matched a complete 313-tick
changed-skill-result conversation. All **28 timed three-backend groups** matched
token/control/logit records, skill events, attention isolation and final state.

| Backend, 28 conversations each | Process CPU time | Wall time | Peak process RSS, decimal MB |
| --- | ---: | ---: | ---: |
| Packed full evaluation | 170.39 s | 187.53 s | 274.48 |
| Direct exported C | 347.31 s | 361.29 s | 272.01 |
| Incremental packed evaluation | 141.88 s | 153.55 s | 372.42 |

The direct program used **2.04× the CPU time** of packed full evaluation and
**2.45×** that of incremental evaluation. Its wall time was 1.93× and 2.35×,
respectively. Literal extraction works exactly, but this implementation does
not provide an inference speedup. Peak RSS is comparable to packed full
evaluation; the small difference from a single fresh-process probe does not
establish a general RAM advantage. Timing occurred under changing background
load, so these are shared-machine measurements, not dedicated-machine claims.

Task accuracy is preserved too: 12/14 distinct selected cases are correct,
including all in-range cases; both existing out-of-range failures remain.
That is 24/28 teacher-correct timed groups. The selection covers 14 of the
484 held-out cases, not the full corpus.

The export has **347,999,165 bytes of C source** and a **173,166,832-byte native
library**. The original ZIP archive is 38,679,082 bytes and expands into
136,745,556 bytes of packed arrays. Native code replaces those arrays, while
the 48,729,200-byte activation workspace remains. The final resumed build took
1,519.41 seconds with 374 unchanged object files reused from partial attempts;
that duration is not a clean-build measurement. The build history records the
function-partitioning change and cache reuse.

Evidence: [summary and provenance](results/reglu_export_cpu/report.json),
[all timed groups](results/reglu_export_cpu/pairs.jsonl),
[raw trajectory checks](results/reglu_export_cpu/validation.json),
[evaluation log](results/reglu_export_cpu/evaluation.log),
[unit tests](results/reglu_export_cpu/unit-tests.json),
[generated source hashes](results/reglu_export_cpu/export-manifest.json),
[build history](results/reglu_export_cpu/build-history.json),
[environment](results/reglu_export_cpu/environment.json),
[internal staging](results/reglu_export_cpu/internal-staging.json), and
[interrupted-run diagnosis](results/reglu_export_cpu/aborted-external-drive-run/crash-summary.json).
Separate `memory-*.json` files retain each completed RAM probe.

## Scope

This is the full shipped **bounded inline toy**, with four transformer layers,
width 128, depth-two serial actors, a 160-token cache and one addition skill.
It is not the production M5c model or the complete skill inventory. No GPU
execution, language retraining, external filesystem or networking is introduced.
Finite exact comparisons provide regression evidence; they are not a formal
proof over all possible int64 states. The direct export retains the numerical
bounds and checked-overflow behavior of the original network.

Related: [fully lowered toy](tfs_flat_reglu_toy.md),
[packed CPU baseline](tfs_packed_reglu_toy.md),
[incremental CPU baseline](tfs_packed_reglu_fast.md).
