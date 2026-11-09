# Compiled tern vs C on scalar loops

`bench.tern` and `bench.c` are the same three programs: collatz steps for n < 1M, recursive `fib(35)`, and a
100k-element list summed 1000 times (`s + xs[i] * 3 + 1`). `run.sh [REF ...]` compiles `bench.tern` from each
git ref (default `main` and the working tree, `.`) and `bench.c` under clang `-O0`, `-O2 -ftrapv` and `-O2`,
checks every version prints the same results, and reports best and median of `RUNS` (default 5) runs:

```sh
scripts/research_codegen/run.sh            # main vs the working tree
RUNS=9 scripts/research_codegen/run.sh origin/main .
```

The fair target is `-O2 -ftrapv`: tern's ints are checked (40 trits) and its list reads bounds-checked, which
plain `-O2` doesn't pay for.

## 2026-11-09: where the time goes, and the range check

Native ARM64 (M4 Pro, shared with a training run; best of 5), before this change:

| benchmark | tern | C `-O0` | C `-O2 -ftrapv` | C `-O2` |
|---|---:|---:|---:|---:|
| collatz | 445 ms | 802 | 281 | 164 |
| fib(35) | 60 | 77 | 47 | 39 |
| list sum | 197 | 156 | 118 | 62 |

On x86 (4-core Linux container, idle; the ARM64 assembly translated by `tern/x86.py`), with the checks removed
by hand (wrong code in general, for measuring only), median of 5:

| build | collatz | fib(35) | list sum |
|---|---:|---:|---:|
| as on main | 498 ms | 72 | 200 |
| no list bounds checks | ~495 | ~72 | ~190 (noise) |
| no int range checks | 452 | 56 | 108 |
| neither | 450 | 56 | 88 |

So the int range checks, not the bounds checks, are most of the list loop's gap, and in `s + xs[i] * 3 + 1`
they can't be proved away (the values come from the list). The change made here makes each check cheaper
instead (`CodeGen.checked` in `tern/compiler.py`, `checked` in `tern/tc/gen.tern`):

- before, an int `+` / `-`: `adds x2, a, b; b.vs slow; cmp x2, x28; ccmn x2, x28, #8, le; b.lt slow`
  (5 instructions, 2 branches, flags chained through 3 of them);
- after: `add x2, a, b; add x3, x2, x28; cmp x3, x28, lsl #1; b.hi slow` (4, 1 branch). x28 = MAX =
  (3^40 - 1) / 2, and x2 + MAX as an unsigned number is at most 2 MAX exactly when x2 is in range. This also
  holds for a 64-bit sum that wrapped: both operands are in range, so the true sum + MAX is in [-MAX, 3 MAX],
  and 3 MAX < 2^64, so no wrapped value lands in [0, 2 MAX]. The 64-bit overflow branch is not needed.
- `*` keeps its 64-bit overflow test (`smulh`) and uses the same range compare instead of `cmp` + `ccmn`
  (same count, and no `ccmn`, which x86 has to emulate with a branch).

On x86 this measured collatz -3% (512 -> 494 ms), fib and the list sum unchanged: there the loops' variables
x24-x27 live in memory (`tern/x86.py`, "Registers"), which swamps the checks. The ARM64 effect is to be measured on
the Mac with `run.sh`.

## Does it pay off on real programs? (2026-11-09, x86 container, idle)

Three real workloads, each built by compiler.py from `main`, from this change, and from this change plus a hack
that loads MAX into x28 once in `main` instead of in every function's prologue (correct only for
single-threaded programs; for measuring the idea before building it). Median of 7 alternating runs; outputs
equal across builds (ternc's own: equal between the two builds from this branch, whose ternc source changed):

| workload | main | range check | + MAX once |
|---|---:|---:|---:|
| ternc compiling tern/tc (bootstrap stage 1, 28k lines) | 3626 ms | 3749 | 3599 |
| `examples/tparse_dump.tern` on six tern/tc files | 168 | 169 | 166 |
| `examples/energy_hopfield.tern 160 3` | 807 | 781 | 781 |

All within noise (run-to-run spread about ±5%). The profiles (perf) say why: the compiled tern code is a small
share of the time.

| workload | generated code | tern runtime (C) | libc | kernel |
|---|---:|---:|---:|---:|
| ternc | 26% | 43% | 20% | 10% |
| tparse | 15% | 37% | 17% | 31% |
| hopfield | 0.4% | (tensor kernels, ~99% in C) | | |

The top entries are the collector (`collect_from` 17-18%), allocation (`rt_alloc`, `rt_alloc_atomic` 10-16%),
page faults (10% in ternc's kernel share, more in tparse's), and string lengths (`strlen` + `rt_gc_strlen`
about 12% of ternc: strings are NUL-terminated, so a length is a scan unless remembered), then `strcmp`. So
better instruction selection in the compilers can't move ordinary programs by more than a few percent; the
collector, the allocator and the string representation can. That is where the next speed work belongs
(profile on the Mac first: macOS's allocator and page-fault costs differ from Linux's).
