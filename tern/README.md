# tern: tree-walking interpreter

A first, dynamically checked implementation of the core features from point 3 of the brief. It fixes the semantics that the ARM64 compiler will later have to reproduce.

```sh
uv run python -m tern examples/demo.tern   # run a file
uv run python -m tern                      # REPL
uv run pytest tests                        # tests
```

The user-facing language reference (syntax, every builtin, pitfalls, idioms; its examples are tests) is `docs/LANGUAGE.md`. [`examples/algorithms/`](../examples/algorithms/README.md) showcases algorithms that genuinely benefit from ternary (ternary similarity search, TCAM-style wildcard matching, the ternary Golay code over GF(3), 3-way quicksort on `<=>`, SQL NULLs as Kleene logic), with measured results. `uv run python -m tern.check file.tern [--json]` type-checks without building and prints each error with the source line, a caret and a fix hint (`tern/diagnostics.py`); interpreter errors get the same treatment.

## Values

| type | literals | notes |
|---|---|---|
| `int` | `42`, `0t+-0+` (= 19) | 40-trit balanced integer, range ±6,078,832,729,528,464,400 |
| trit | `'-'`, `'0'`, `'+'` | a balanced digit: a number (`sign(x)`, `v[i]`) or an ordering (`a <=> b`) |
| logic | `true`, `unknown`, `false` | Kleene truth value: comparisons return it, `if` / `while` take it. Printed as `true` / `unknown` / `false` |
| float | `1.5` | hardware f64; mixing with int in an operator is an error, so use `float(n)` / `int(x)` (rounds to nearest) |
| list | `[1, 2]`, `a[i]`, `push(a, v)`, `len(a)` | |
| str | `"..."`, escapes `\n \t \r \\ \"` | immutable UTF-8 text; lengths and indices in bytes (see [Standard library](#standard-library)) |
| chan, task | `chan()`, `spawn f(x)` | a typed channel `chan[T]` and a task handle `task[T]`; see "Tasks and channels" |

### logic vs trit

The digit `'0'` used to mean "unknown" in logic, "equal" from `<=>`, "zero" from `sign()` and a skipped weight, so `if a <=> b { ... }` failed exactly when `a` equalled `b`. Truth values are therefore their own type, `logic`: comparisons return `true` / `false`, `if` / `while` accept only logic, and `<=>` keeps returning a trit (an ordering, to `match` on). Both use the same -1 / 0 / +1 encoding (false / unknown / true), so `&` `|` `-` are the same min / max / negate on both, and compiled code is identical: the split is type-level only. Mixing them in one operator is an error (like int / float); convert with `logic(t)` (`'+'` → true, `'0'` → unknown, `'-'` → false) and `trit(l)`. Belnap's fourth value ("both") is out of scope, but the unused (1,1) state of the (p, n) encoding could carry it later.

## Operators

| op | on logic | on trits | on ints |
|---|---|---|---|
| `a & b`, `a \| b` | Kleene AND / OR (min / max, false < unknown < true) | min / max | applied to each of the 40 trits |
| `a && b`, `a \|\| b` | the same values, short-circuit: `b` is skipped when `a` is false (`&&`) / true (`\|\|`); compiled as one compare-and-branch on the -1 / 0 / +1 register, then `csel` | error | error |
| `-a` | Kleene NOT | negate | negate (flips every trit) |
| `rot a` | error | `-` → `0` → `+` → `-` | applied to each of the 40 trits |
| `<` `<=` `>` `>=` | error | logic `true` / `false` (order `- < 0 < +`) | logic `true` / `false` |
| `==` `!=` | logic; value equality (`unknown == unknown` is `true`) | logic | logic |
| `a <=> b` | error | trit `'-'`, `'0'` or `'+'` | trit `'-'`, `'0'` or `'+'` |
| `+ - *` | — | wrap symmetrically (keep the low 40 trits) |
| `a / b`, `a % b` | — | quotient rounded to nearest (ties toward zero); balanced remainder, \|r\| ≤ \|b\|/2 |
| `a << k`, `a >> k` | — | trit shifts; `>>` truncates, which in balanced ternary is round-to-nearest |

Binding from loosest to tightest: `|`, `&`, comparisons (they don't chain), `+ -`, `* / %`, `<< >>`, then unary `-` and `rot`. Mixing ints, trits and logic in one operator is an error.

## Control flow

```
let x = 0t+-0+
fn sign_word(n) {
    return match n <=> 0 { '-' => "negative", '0' => "zero", '+' => "positive" }
}
if x > 10 { print("big") } else { print("small") }
while x > 0 & x != 7 { x = x - 1 }
let seen = match tvec_any(tvec(['0', '-'])) { true => "yes", false => "no", unknown => "maybe" }
```

- `match` is an expression. A match over trits must cover `'-'` `'0'` `'+'` or include `_`; a match over logic must cover `true` `false` `unknown` or include `_`; a match over ints must include `_`. Arms mixing trit and logic patterns are an error.
- `if` and `while` take a logic value. `unknown` is a runtime error ("condition is unknown; use match to handle it"), so unknown values must go through `match`. A trit (e.g. `if a <=> b`) or any other type is an error: at run time in the interpreter, at compile time in the compiler ("condition must be logic, got trit").
- Functions are first-class closures. Blocks are lexically scoped.

Builtins: `print`, `tern(x)` (to `0t` text), `sign(x)` (int → trit), `int(t)` (trit → -1/0/1, float → nearest int; not defined on logic), `logic(t)` (trit → logic), `trit(l)` (logic → trit), `float(n)`, `len`, `push`, `abs`, `min`, `max` (int or float), `INT_MAX`, `ints_zeros(n)` / `floats_zeros(n)` (an int / float vector of n zeros); and the [standard library](#standard-library) below.

Element assignment `a[i] = v` works on lists, int vectors (`ints`, v must be an int) and float vectors (`floats`, v must be a float), with the same index rules and message as reading (`index 5 out of range for length 3`). The array, the index and the value are evaluated in that order, then the index is checked. On a tvec variable, `v[i] = t` has value semantics instead (see "Packed trit vectors"). Slices `a[lo..hi]` (lists, ints, floats, tvecs, strings) are half-open, bounds-checked (`0 <= lo <= hi <= len`) and always a new value (a shallow copy for lists; string slices are in bytes and must fall on UTF-8 character boundaries, like `substr`); compiled: `rt_list_slice` / `rt_ints_slice` / `rt_fvec_slice` (rt_par.c), `rt_tvec_slice`, `rt_str_slice`. Compiled code calls `rt_list_set` / `rt_ints_set` / `rt_fvec_set` in `tern/rt_par.c`; float vectors can also be indexed in compiled code now.

## Data-parallel loops: `parallel for`

```
let steps = ints_zeros(n)
parallel for i in 0..n {          # all CPU cores (compiled)
    let c = i + 1
    let s = 0
    while c != 1 { if c % 2 == 0 { c = c / 2 } else { c = 3 * c + 1 }; s = s + 1 }
    steps[i] = s
}
gpu parallel for i in 0..len(x) { out[i] = (x[i] & y[i]) | rot (x[i] * y[i]) }   # Apple GPU (Metal)
```

`lo..hi` is half-open (no iterations when hi <= lo); both ends are ints evaluated once, lo first. **The meaning is exactly the sequential loop** over i = lo, lo+1, ..., hi-1; the interpreter runs it that way. `parallel`, `gpu`, `for` and `in` are not reserved words: they are names everywhere except at the start of this statement.

Running iterations at the same time is only correct when they are independent, so the body is checked statically (`tern/parallel.py`, shared by interpreter and compiler; the compiler adds the type rules):

- It may read any variable from outside the loop, and declare and assign its own locals (`let`), which must hold an int, float, trit or logic.
- It may write outside state only as `a[i] = v`: `a` an outside list / ints / floats and the index exactly the loop variable. An array written that way may itself be read only as `a[i]`; reading it at another index is rejected ("also read at another index"), since that would race.
- It may not assign outside variables or the loop variable, nest another parallel loop, define functions, `return`, `print`, `push`, build lists, use fields, index anything but a variable (`a[j][k]`), or call anything except the pure builtins `abs min max sign int float logic trit len tvec_get tvec_len tvec_count tvec_all tvec_any tvec_dot tvec_hamming tvec_agree tvec_sum tvec_find` and parallel-safe top-level functions (below); nested functions, closures and function values can't be called. The compiler also rejects any value that is not an int / float / trit / logic apart from outside arrays used directly by indexing / `len` / `tvec_*` (so `tfloat` arithmetic or `v & w` on tvecs, which allocate, are errors). Together these mean **a body never allocates**.
- **Function calls.** A body may call a top-level function `f` if f and everything it calls, transitively, is parallel-safe: it uses only its parameters and its own (scalar) locals (no outside variables: pass them as arguments; `INT_MAX` is fine), assigns only its locals and parameters, writes no array elements, doesn't print / push / build lists / use strings or fields / define functions / call function values, and calls only pure builtins and parallel-safe top-level functions. `return` is fine; recursion is allowed on the CPU and rejected on the GPU. An outside array passed to a function counts as read at an unknown index, so an array the body writes can't be passed. Errors name the chain and the line: `parallel for: cannot call f() in the body: f() -> g() prints at line 7`. Imported module functions qualify the same way (their module-level variables are "outside"). The compiler checks types per instance of a generic callee (same rules: only int / float / trit / logic values and arrays passed through), so a callee never allocates either; on the CPU the existing compiled instance is called from the worker threads, on the GPU each (instance, argument kinds) becomes an MSL function (arrays as pointer + length), errors propagate through a `bad` flag.
- Aliasing is checked when the loop starts: if an array written in the body is the same object as another array variable the body uses (`let b = a`, then write `a[i]` and read `b[...]`), it is a run-time error, identical in the interpreter and compiled code.

If an iteration fails (index out of range, division by zero, an unknown condition), the program stops with that error. The interpreter (and the GPU path, see below) reports the lowest failing i; on the CPU path, when several iterations fail, which message is printed is unspecified.

### Reductions: `parallel sum / min / max / all / any`

```
let loss = parallel sum k in 0..len(err) { err[k] * err[k] }      # an expression
let worst = gpu parallel max k in 0..n { abs(err[k]) }
let ok = parallel all i in 0..n { w[i] >= -1 & w[i] <= 1 }
parallel for q in 0..len(grad) { grad[q] = parallel sum b in 0..batch { e[b] * x[b * m + q] } }  # nested: sequential per q
```

The body follows the `parallel for` rules except that it writes no arrays, and its last statement is an expression: the iteration's value. The result is defined as the left-to-right fold over i = lo..hi-1, and every implementation gives exactly that:

| op | values | result | empty range |
|---|---|---|---|
| `sum` | int or trit (trits count -1 / 0 / +1) | int: the sum wrapped into the 40-trit range, as `+` wraps | 0 |
| `min` / `max` | int or trit | the same type | run-time error `parallel min over an empty range (lo..hi)` |
| `all` / `any` | logic | Kleene AND / OR (min / max on false < unknown < true); every iteration is evaluated | true / false |

**Why parallel = sequential, exactly.** tern's `+` on ints is addition in Z/3^40 with balanced representatives: `wrap(a + b)` is the residue of a + b, and residue addition is associative and commutative. So `wrap(wrap(a + b) + c) = wrap(a + wrap(b + c))`, and any grouping or order of a wrapping sum (per-chunk sums combined in chunk order on the CPU, a threadgroup tree on the GPU) gives the same bits as the interpreter's left-to-right sum, at and across the ±INT_MAX wraparound. min / max are associative and commutative on ints. `tests/test_parallel2.py` checks chunked, tree-shaped and shuffled wrapping sums of edge values (±INT_MAX, ±(INT_MAX-1), ...) against the sequential fold, and runs 100003-element wrapping sums compiled sequentially, on the CPU cores and on the GPU against the interpreter.

**Floats are rejected** (interpreter and compiler): float `+` is not associative, so a parallel float sum would depend on the grouping and could not equal the interpreter's sequential sum without fixing one grouping everywhere (and min / max differ on -0.0 / NaN by order). Sum scaled ints (fixed point) instead, or use a `while` loop.

Implementation: the body is outlined as `value(ctx, i)`; `rt_par_reduce` (`tern/rt_par.c`) splits the range into the same chunks as `parallel for`, folds each chunk left to right, then folds the chunk results in order (`rt_par_combine`: `rt_add`, min, max). On the GPU (`rt_gpu_par_reduce`), each thread computes its value in `tern_iter`, a threadgroup of 256 threads combines them in a tree in threadgroup memory (out-of-range or failed threads contribute the identity: 0, ±INT_MAX, true / false), one partial per threadgroup is written, and the host folds the partials. Errors work as for GPU loops: the lowest failing iteration is re-run on the CPU for the exact message. A reduction (or loop) started inside a running parallel body, e.g. one in a called function, runs sequentially on its thread (`par_depth`); in a GPU kernel it is an inline loop.

### CPU: `parallel for`

The compiler outlines the body as a function `body(ctx, i)`, snapshots the outside variables it reads into a context array (they cannot change during the loop: the body cannot assign them, and array contents are only written element-wise at `i`), and calls `rt_par_for` (`tern/rt_par.c`), which splits the range into ~8 contiguous chunks per core and runs them with GCD `dispatch_apply`. Because the body never allocates, worker threads never enter the garbage collector, and the calling thread is blocked in `dispatch_apply` (running chunks itself), so nothing allocates during the loop: CPU threading is safe with today's single-threaded GC, and stays safe with a thread-safe one.

### GPU: `gpu parallel for`

The compiler also translates the body to a Metal Shading Language kernel (`tern/msl.py`), one thread per iteration, embedded in the executable as source; `tern/rt_gpu_lang.m` compiles it at first use (cached per process by a hash of the source; the first loop pays ~30-100 ms of Metal compile), wraps the arrays as `MTLBuffer`s and dispatches n threads, then waits.

- Supported on the GPU: int, trit and logic values (all held as `long`, -1 / 0 / +1 for trits and logic, as on the CPU), arrays `ints`, lists of int / trit / logic (read and write), `tvec` (read), the operators on those types, `if`, `while`, `for i in lo..hi` (not over arrays), `break` / `continue` in nested loops, `match`, `abs min max sign int(trit) logic trit len tvec_get tvec_len`, the binary bit builtins `bit_and bit_or bit_xor bit_shl bit_shr` (64-bit two's complement, result wrapped like `+`; for hash-based PRNGs such as lowbias32, `examples/int_gpu.tern`), calls of parallel-safe non-recursive top-level functions, and nested reductions. Anything else is a compile error naming the construct.
- **Ints are bit-identical to the CPU**, including the symmetric 40-trit wrap, which the kernel implements exactly in 64-bit arithmetic (Metal has no 128-bit integers): `+` / `-` detect leaving the ±INT_MAX range and add or subtract 3^40 modulo 2^64 (exact, since the wrapped result fits); `*` is one 64-bit multiply when both operands are below 2^31 in magnitude (the product is then below 2^62 < INT_MAX: no wrap; the common case in integer kernels), otherwise it splits both operands around 3^20 (`a = a1·3^20 + a0`, balanced), drops the `a1·b1·3^40` term, reduces the cross term modulo 3^20 and adds `a0·b0`, with every intermediate below 2^63; `/` `%` round to nearest (ties toward zero) as on the CPU; `<<` `>>` are `*` `/` by 3^k; `&` `|` `rot` go digit by digit. `tests/test_parallel.py` checks every operator on random and extreme operands against the interpreter.
- **Floats are not allowed in GPU loops** (compile error): Metal has no f64, and f32 would silently change results. Use `parallel for` (CPU, exact f64) for float bodies. The interpreter rejects the same programs with the same message (`parallel.gpu_error`, mirroring `par_check_nodes`: unsupported builtins first, then the first float node in pre-order): float literals and builtins before the program runs (`gpu_static_check`), outside float values when the loop starts, and a float a called function returns when it is stored.
- Memory: unified memory lets the GPU read a tern array where it is. The page-aligned range around its data is wrapped with `newBufferWithBytesNoCopy` (the GC heap is mmap'd in 16 KB pages, the VM page size) and the kernel gets the data's offset, so nothing is copied. If Metal refuses a range (or `TERN_GPU_COPY=1`), the data is copied into a shared buffer and copied back after the dispatch if the body writes it.
- Errors: a failing thread records its iteration (atomic min) and returns without committing; writes to `a[i]` are buffered in a thread-local and stored only when the iteration finishes. The host then re-runs the lowest failing iteration on the CPU with the outlined body, which stops the program with exactly the interpreter's message (the replay sees the pre-loop element values, since nothing from the failed iteration was committed and other iterations' writes are invisible to it).
- Fallback: without a Metal device, with more than 2^32 - 1 iterations, or with `TERN_PARALLEL=cpu`, a GPU loop runs on the CPU path.

Environment: `TERN_PARALLEL=seq` runs every parallel loop sequentially on one thread (timing, debugging); `TERN_PARALLEL=cpu` sends GPU loops to the CPU path; `TERN_GPU_COPY=1` forces copy-in / copy-out; `TERN_GPU_LOG=1` prints the device and one line per GPU loop (threads, buffers, copies) to stderr.

`examples/parallel.tern` times both kinds of loop against a sequential `while`. Apple M4 Pro (14 cores), best of 3, while another job was training on the GPU:

| work (n = 1,000,000) | sequential | `parallel for` (CPU) | `gpu parallel for` | GPU first call (incl. Metal compile) |
|---|---|---|---|---|
| Collatz steps of 1..n | 379 ms | 37 ms | 35 ms | 69 ms |
| `((x & y) \| rot (x*y)) - (x >> 3)` on 40-trit ints | 6157 ms | 756 ms | 107 ms | 112 ms |

(The second row is slow sequentially because trit-wise `&` `|` `rot` on ints go through a per-call plane conversion in `rt.c`; the GPU kernel does the same digit loop inline.)

`examples/parallel_train.tern` is a small integer training run written only with parallel loops, reductions and called functions: a ternary layer learns a hidden ternary teacher (GPU matvec via a called `neuron()` holding a nested `parallel sum`, an integer squared-error `parallel sum`, a per-weight gradient as a batch reduction nested in a `gpu parallel for`, a `parallel max` for scaling, and a stochastic ternary update drawing from a counter-based hash PRNG written in tern). The interpreter, `TERN_PARALLEL=seq`, `TERN_PARALLEL=cpu` and the GPU print the same losses and checksum (`-1243911632318380915`); `tests/test_parallel2.py` checks it.

### GPU kernels: `gpu kernel` / `gpu fn`

Typed GPU code for the kernels `gpu parallel for` can't express (threadgroup memory, barriers,
simdgroup reductions and shuffles, atomics, the 8 × 8 simdgroup matrix units, fixed-width integers
that wrap like C's); language reference: docs/LANGUAGE.md §32. Three modules, shared by the
interpreter, the compiler and the ahead-of-time generator:

- `tern/gpuk.py`: the checker. Every expression gets one fixed-width type (no implicit conversions;
  a literal takes the other operand's type and must fit), `let` / `=` keep types, the builtins are
  typed per argument. Records the types per node, the arrays declared (`shared` / `local` / `mats`),
  the device buffers each kernel writes (const in Metal otherwise), the call graph (no recursion) and
  whether a kernel uses simdgroup operations (then its threadgroup size must be a multiple of 32).
- `tern/gpuk_sim.py`: the reference semantics. Python source is generated per gpu function and run
  with every thread of the launch in lockstep: a value is a numpy array over the N threads in its
  type's dtype (numpy's fixed-width arithmetic wraps like Metal's), control flow is masks (an `if`
  runs both branches under complementary masks, a loop runs until no thread is active, `break` /
  `continue` / `return` clear lanes from the mask), a gpu fn call passes the caller's mask.
  Threadgroup memory is a (groups × n) array, simdgroup matrices (simdgroups × 8 × 8) float64 arrays
  of integers. The lockstep order is one valid schedule; what would make the GPU's result depend on
  the schedule is checked instead: every threadgroup / device array keeps, per element, the thread
  that wrote it and the thread(s) that read it since the last barrier (device: in the launch), so a
  read of another thread's write, or a write over another thread's read or write, is a "race"
  error; a barrier must be reached by all threads of its threadgroup; 64-bit simdgroup reductions
  and every shuffle need their lanes active; matrix operations need the whole simdgroup and uniform
  operands; `mat_mma` checks Σ|a b| + |c| ≤ 2^24 per element (then any summation order is exact);
  float → int conversions must be in range; threadgroup memory must be written before it is read.
- `tern/gpuk_msl.py`: Metal. Signed `+ - *` go through the unsigned type (`as_type`), so they wrap and
  the Metal compiler can't assume no overflow; shift amounts are masked; `floordiv` / `floormod` /
  `quot` / `rem` use one hardware division plus a fix-up and give 0 for a zero divisor; every call is
  hoisted into a temporary in evaluation order (so `select` and `&` evaluate both sides, and a
  simdgroup operation runs with the same active lanes as in the simulation); 64-bit simdgroup
  reductions and shuffles are butterflies of 32-bit shuffles; `#pragma METAL fp math_mode(safe)` and
  `fp contract(off)` keep float32 operations IEEE-rounded and unfused, like numpy's. Kernel interface:
  buffers get indices in parameter order; each run of consecutive scalar parameters is one `constant`
  struct of C layout at the index of its first scalar; thread positions come in as attributes and go
  to gpu fns as a `tern_ids` struct.
- `tern/gpuk_ptx.py`: PTX for NVIDIA (docs/cuda.md: the module, parameter ABI and instruction subset),
  `uv run python -m tern.gpuk_ptx file.tern -o file.ptx`. gpu fns are inlined; statements without warp
  collectives branch normally, the others run every lane of the warp in lockstep with the simulation's
  mask in a predicate and collectives on the full membermask; simdgroup matrices are two floats per lane
  in Apple's layout, `mat_mma` by shuffles (no tensor cores). tests/test_gpuk_ptx_emit.py runs ptxas on
  every kernel program.

Compiled programs: `launch(k, groups, args...)` evaluates its arguments onto the stack and calls
`rt_gpuk_launch` (tern/rt_gpu_lang.m) with the program's MSL (its kernels prefixed `tk_` to stay clear
of Metal's names), the kernel's name and a signature string (`name;tx,ty,tz;b:x;sI:n;...`). The runtime
checks contiguity and scalar ranges (the interpreter's messages), compiles the library once per
process (safe math), binds tensors in place (the heap windows of `rt_metal_heap_view`), packs scalar
runs with `setBytes`, dispatches the threadgroups, waits, and bumps each buffer tensor's version (so
cached packed copies of a tensor a kernel wrote are rebuilt). A GPU batch in progress is synced first —
except for the launch itself: inside `gpu_batch_begin` .. `gpu_batch_end` (`rt_batch_on`) a launch is
queued (`gk_launch_batched`): a batch op is opened, the kernel is encoded on the batch's encoder after a
buffer barrier, tensors are bound through `rt_metal_view` (kept alive until the sync) and recorded once per
batch as possibly written (`rt_batch_out_once`, so a CPU tensor op on them syncs first), scalars by
`setBytes`; nothing waits. A program's MSL is compiled into one library, once (per source hash); pipelines
per kernel. `TERN_GPU_LOG=1` prints each launch with its GPU time (or "queued"); `TERN_GPU_BATCH_PROF=1`
times queued launches per kernel name. The float32 hybrid trainer (examples/hybrid_kernels.tern,
hybrid_model.tern, hybrid_train.tern; triadic/README.md section 52) is ~150 launches per step in one batch.

Ahead of time: `uv run python -m tern.gpuk_msl file.tern -o file.metal` (a file holding only gpu
kernels and fns). The runtime's own kernels are built this way and checked in: `tern/gpu/*.tern` →
`tern/metal/*_tern.metal`: iops (the GPU batch kernels: norms, RoPE, elementwise ops, idot, the trit update;
rt_gpu_batch.m), imma (every matrix-unit kernel: the BitLinear forward and its fused epilogues, dx, dW, the
error quantizers), ihead (head logits, loss, backward), iattn (attention), tmm (tensor `@`), igemm (int64
GEMM fallbacks; all rt_metal.m). They keep the hand-written kernels' names and bindings, so the host code
is unchanged; `TERN_GPU_KERNELS=metal` selects the hand-written originals, `=tern` the tern ones
everywhere (default: all but ihead). Tests: tests/test_gpu_kernels.py (every operation on edge values,
interpreter == Metal; the undefined-behavior errors; the static rules in both implementations),
tests/test_gpu_{iops,imma,ihead,iattn,tmm,igemm}.py (each runtime kernel launched directly: interpreter ==
Metal == the CPU builtins / tensor ops, and the generated .metal files up to date),
tests/test_gpu_training.py and tests/test_tensor_gpu.py (through the runtime: tern == hand-written == CPU).
Speed and what stays hand-written: docs/gpu_training.md "Kernels written in tern".

Output: stdout into a file or a pipe is block-buffered (the C default), but a long run's progress still reaches
it as it is printed (tern/rt.c, stdout_line): a print flushes when the last flush is 50 ms old, so a lone line
goes out at once and a burst of lines costs one write per block, as before; a flusher thread, started at the
first burst, writes a burst's tail once 50 ms pass without a print. (setvbuf _IOLBF would cost a write per
line, ~10x on 1M short lines: macOS stdio writes each line of one big string separately too.) A terminal keeps
libc's line buffering. `TERN_LINE_BUFFERED=1` flushes at every newline, `TERN_STDOUT_BUFFERED=1` keeps plain
block buffering; `python -m tern` does the same (tern/__main__.py, stdout_print). Test:
tests/test_stdlib.py::test_stdout_progress_reaches_a_pipe_before_exit.

## Modules and imports

```
import geometry                  # geometry.tern; members as geometry.area(3), geometry.scale
import shapes.circle             # shapes/circle.tern, bound to the last component: circle.area(1)
import shapes.circle as c        # alias: c.area(1)
from geometry import area, scale as k
from geometry import (
    area,
    id,
)
```

- **Files.** `import a.b.c` loads `a/b/c.tern`, looked up next to the importing file, then next to the main file, then in each directory of `TERN_PATH` (separated by `:`), then in the standard library `tern/std/` (`json`, `http`, `bpe`, `npz`, `unicode_classes`; docs/tern_pipeline.md). Both CLIs (`uv run python -m tern main.tern`, `uv run python -m tern.compiler main.tern --run`) resolve imports this way; `Interpreter.run(src, path)` / `run_file(path)` and `compile_source(src, path)` / `build(src, out, path)` take the main file's path (without one, imports are looked up in the current directory).
- **Syntax.** Imports are statements at the top level of a file (anywhere there, conventionally first; inside a block they are an error). `import`, `from` and `as` are contextual: they remain ordinary names elsewhere (`let from = 1`).
- **Members and visibility.** A module's members are its own top-level `let` and `fn` definitions. Names starting with `_` are private to the module (`m._helper` and `from m import _helper` are errors); everything else is public. Imports are not re-exported: `import a` does not give access to what `a` imports. Members are read through `m.name` or a `from` import; a module global can only be assigned inside its module (`from m import x; x = 1` is an error), but functions of the module may change it and importers see the new value.
- **Initialization order.** Each module is loaded and its top-level statements run exactly once, depth first in the order of the import statements, every module after the modules it imports, and all of them before the main file's first statement (wherever the imports appear in it). For `main` importing `a` then `b`, both importing `c`: `c`, `a`, `b`, `main`. Interpreter and compiler run the same order.
- **Cycles** are an error that shows the chain, at the import that closes it: `b.tern:2:1: import cycle: a.tern -> b.tern -> a.tern` (importing the main file from a module is one, too).
- **Names.** Lookup is lexical. A name is a local (parameter, `let` earlier in an enclosing block, `fn` anywhere in an enclosing block), else one of the file's own top-level definitions or imported names / module aliases, else a builtin. So locals shadow imports and module aliases, a module may define `len` without affecting other files, and a file can't both import a name and define it at top level (error: "'f' is already imported in this file"); importing two different things under one name is an error too. A module can't see the main file's or other modules' globals unless it imports them: an undefined name in an imported module is an error when the program is loaded (in the main file it stays the error it was).
- **Errors** in an imported module carry its path: `lib/util.tern:2:14: '*' between int and str`. Errors in the main file keep the `line:col: ` format (the CLIs prefix the main file's name, as before).

How it works (`tern/modules.py`): imports are resolved before anything runs. Every top-level definition of an imported module is renamed `<module>.<name>` (its dotted path relative to the main file's directory or its `TERN_PATH` entry, e.g. `shapes.circle.area`), and every reference to it rewritten; identifiers can't contain `.`, so these never collide with user names. The result is one ordinary program, the modules' statements in initialization order followed by the main file's, which the interpreter runs and the compiler compiles as a whole: one executable, with symbols `_f_shapes.circle.area` (generic instances `_f_geometry.id_N`) and global slots `_g_geometry.scale_N`. Type inference sees all modules at once, so generic functions from another module are generalized (by call-graph SCC, as before) and monomorphized at each use site. A program without imports is not touched.

Not yet: assigning another module's global from outside it, re-exports, `import *`, relative imports (`..`). Run-time and type errors name a member by its mangled name (`undefined name 'geometry.area'`). New kinds of top-level definitions (e.g. type declarations) become members by adding their node to `modules.DEFINITIONS` (and renaming their uses in `Resolver`).

## Standard library

Interpreted by `tern/stdlib.py`, compiled to calls into `tern/rt_std.c` (except the string functions `split` ... `try_find`, written in tern: "Standard library written in tern" below); `tests/test_stdlib.py` checks that both give the same output and exit code. Errors are tern runtime errors (exit code 1; file errors name the path). Where failure is an expected outcome there is a non-failing **`try_` variant** returning a `Result` (`Err(message)`, the same message the failing builtin reports) or an `Option` (see "Recoverable errors" below); the failing builtins stay for scripts where an error should just stop the program.

**Program arguments, environment, exit.**

| builtin | result |
|---|---|
| `args()` | list of str: the program's arguments, without the program / file name. `uv run python -m tern prog.tern a b c` or `uv run python -m tern.compiler prog.tern --run -- a b c` (or `./prog a b c`) gives `["a", "b", "c"]` |
| `env(name)` | the variable's value, `""` if unset; `has_env(name)` (logic) tells unset from empty, and `get_env(name)` (prelude) gives an `Option[str]`: `Some(value)` or `None` |
| `exit(code)` | flushes stdout and ends the program with exit status `code` (mod 256, as the OS takes it) |

**Strings** are immutable UTF-8 (compiled: NUL-terminated `char *`, so they cannot hold NUL bytes). Lengths, indices and offsets count **bytes**, not code points: `len("é")` is 2, `s[i]` is the byte value (an int 0..255), and `substr` offsets must fall on character boundaries (else an error), so a slice is always valid UTF-8.

| builtin / op | result |
|---|---|
| `a + b` | concatenation (`-` `*` ... are errors) |
| `== != < <= > >=`, `<=>` | logic / trit; bytewise order, which for UTF-8 is code point order |
| `len(s)`, `s[i]` | length in bytes; byte at i (`0 <= i < len`, else an error) |
| `substr(s, start, end)` | bytes `[start, end)`; `0 <= start <= end <= len`, both on character boundaries |
| `str(x)` | the text `print` writes for x, for every printable type (int, trit, logic, str, float, tvec, ints, floats, trits, tfloat, rational, decimal, records, sum values, tuples) |
| `format(template, args...)` | each `{}` is replaced by the next argument's `str()` text; `{{` / `}}` are literal braces; too few / many arguments or a lone brace are errors |
| `split(s, sep)` | list of str, like Python's `s.split(sep)` (`split("", ",")` is `[""]`); an empty sep is an error |
| `join(list, sep)`, `trim(s)` | joined str; `s` without leading / trailing ASCII whitespace (space, `\t \n \r \f \v`) |
| `starts_with(s, p)`, `ends_with(s, p)`, `contains(s, sub)` | logic |
| `find(s, sub)`, `replace(s, old, new)` | byte offset of the first match or -1; every non-overlapping match replaced (an empty `old` is an error) |
| `try_find(s, sub)` | `Some(byte offset)` of the first match, or `None` |
| `parse_int(s)` | optional sign, then ASCII digits or `0t` balanced digits (`"-0t+-"` is -2); no spaces or `_`; must fit the 40-trit range |
| `parse_float(s)` | `[+-]digits[.digits][e[+-]digits]` (digits on at least one side of the point), or `inf` / `infinity` / `nan` in any case; correctly rounded. No spaces, hex or `_` |
| `try_parse_int(s)`, `try_parse_float(s)` | `Ok(value)`, or `Err(message)` with the message `parse_int` / `parse_float` would fail with (`"parse_int(): cannot parse 'x'"`, `"parse_int(): '...' is out of range"`) |
| `chr(code)`, `ord(s)` | one-character str of a Unicode scalar value (1..0x10FFFF, no surrogates); code point of a one-character str |

**Files.** Paths are str; text read is checked to be valid UTF-8 without NUL bytes.

| builtin | result |
|---|---|
| `read_file(path)` | the whole file as str |
| `write_file(path, s)`, `append_file(path, s)` | create / truncate, or create / append |
| `read_lines(path)` | list of str split at `\n`, each without its `\n` and a trailing `\r`; a final `\n` adds no empty line; an empty file is `[]` |
| `file_exists(path)` | logic (follows symlinks; true for directories too) |
| `read_bytes(path)`, `write_bytes(path, v)` | binary-safe: the bytes as an `ints` (0..255 each); writing a value outside 0..255 is an error |
| `file_size(path)` | the file's size in bytes |
| `read_bytes_at(path, offset, count)` | bytes `[offset, offset + count)` as an `ints`: fewer at the end of the file, none past it (files larger than memory are read in pieces); a negative offset or count is an error |
| `append_bytes(path, v)` | like `write_bytes`, appending (create / append) |
| `bytes_str(v)`, `str_bytes(s)` | an `ints` of bytes as a str (must be valid UTF-8 without NUL, else an error), and a str's UTF-8 bytes |
| `try_read_file(path)`, `try_read_lines(path)`, `try_read_bytes(path)` | `Ok(...)` of what the failing version returns, or `Err(message)`: `"cannot read <path>: No such file or directory"`, `"<path>: not valid UTF-8"`, `"<path>: contains a NUL byte"` |

**Recoverable errors: Result, Option, `?`.** The prelude's `Option[a] = Some(a) \| None` and `Result[a, e] = Ok(a) \| Err(e)` (docs/LANGUAGE.md section 20):

| builtin / op | result |
|---|---|
| `x?` | the `Ok` / `Some` value of x; on `Err(e)` / `None` the enclosing function returns that value at once. Only inside a function, which must return a `Result` with the same error type (or an `Option`) |
| `try_get(list, i)` | `Some(list[i])`, or `None` when i is out of range (negative included) |
| `unwrap(x)` | the `Ok` / `Some` value; fails with `unwrap() on None` / `unwrap() on Err(<the error as print writes it>)` |
| `expect(x, msg)` | the `Ok` / `Some` value; fails with the message `msg` |
| `panic(msg)` | fails with the message `msg` (exit code 1); has every type, so it fits in a match arm |
| prelude helpers | `unwrap_or`, `is_some`, `is_none`, `map_option`, `and_then`, `ok_or`, `is_ok`, `is_err`, `result_or`, `map_result`, `map_err`, `and_then_result`, `ok`, `get_env` |

**Float math.** `sqrt exp log sin cos tan floor ceil round` (float → float), `atan2(y, x)`, `pow(x, y)`, `abs` / `min` / `max` on floats, constants `PI` and `E` (shadowable, like `INT_MAX`). Domain and range errors give the IEEE result instead of raising: `sqrt(-1.0)` and `log(-1.0)` are nan, `log(0.0)` is -inf, `exp(1000.0)` is inf. `round` rounds ties to even (Python's `round`) and returns a float, like `floor` / `ceil`; `int(x)` converts. `min(a, b)` / `max(a, b)` return b only if it is strictly smaller / larger (Python's rule: `min(0.0, -0.0)` is `0.0`). `sqrt`, `floor`, `ceil`, `round`, `abs`, `min`, `max` are single instructions in compiled code, hence exact. The others call macOS libm in compiled code; the interpreter uses Python's `math`, which on macOS calls the same libm functions (checked bit for bit in `tests/test_stdlib.py`), and where `math` would raise it calls libm through ctypes. On another platform the transcendental functions could differ in the last ulp.

**Random numbers.** xoshiro256**, its state seeded with four splitmix64 outputs, implemented in both (`Rng` in `tern/stdlib.py`), so sequences are identical for the same seed. Until the program calls `rand_seed`, the first draw seeds the state: from `TERN_SEED` (`rand_seed(int(TERN_SEED))`; a decimal int in the tern range, else the runtime error "TERN_SEED='x' is not an integer seed") or, if that is unset or empty, with 256 bits from the OS (`os.urandom` / `arc4random_buf`; compiled, under `pthread_once`). The test suite (`tests/conftest.py`) and the fuzzer set `TERN_SEED=0` so unseeded programs stay differential-testable. `secure_int(lo, hi)` (Python `secrets.randbelow`; C `arc4random_uniform` for ranges up to 2^32, else `arc4random_buf` with rejection) and `secure_bytes(n)` (an `ints` of bytes, like `read_bytes`) are separate and never seeded. `rand_seed(n)`; `rand_int(lo, hi)` uniform in `[lo, hi]` inclusive (rejection sampling, no modulo bias; `lo > hi` is an error); `rand_float()` uniform in [0, 1) (top 53 bits); `shuffle(list)` in place, any element type (Fisher-Yates from the end: swap `l[i]` with `l[rand_int(0, i)]`). **One generator per task**: interpreted, `Rng.st` is the running task's `RngState` (the scheduler switches it in `_resume`); compiled, a thread-local pointer to the task's `rng_t` (main: a static one), so threads never share a state. `spawn` derives the child's state as `seed_state(h)` with `h = k * 0x9E3779B97F4A7C15` mixed with the parent's four state words through splitmix64's output function (`k`: the parent's spawn count, 1-based; `derive_state` / `rt_rng_child`), without drawing from the parent, so the parent's sequence, and every single-task program, is unchanged, and a seeded program's output does not depend on scheduling. An unseeded parent counts as holding the root state (TERN_SEED or the OS, computed once per program); a bad TERN_SEED leaves the child unseeded and its first draw reports the error. Considered and rejected: one shared generator under a lock (no race, but the numbers each task gets would depend on thread timing, so seeded programs would not be reproducible and could not match the interpreter); drawing the child's seed from the parent (changes the parent's sequence when it spawns); xoshiro jump() per spawn (O(k) jumps for the k-th child).

**Time.** `clock_ns()` (monotonic ns), `now_unix()` (seconds since 1970, rounded down), `sleep_ms(n)` (a no-op for n ≤ 0).

**Standard input and TCP.** `read_line()` → `Option[str]` (stdin by lines, flushing stdout first; Python: `sys.stdin.buffer.readline`, C: `getline`), `tcp_connect(host, port, timeout_ms)` → `Result[int, str]`, `tcp_send(h, ints)` → `Result[int, str]`, `tcp_recv(h, max)` → `Result[ints, str]` (none at the end of the stream), `tcp_close(h)`. A handle is the socket's file descriptor in both; failures are `Err` with Python's `str()` of the OSError (`"[Errno 111] Connection refused"`, `"timed out"`), which the C runtime writes the same way (non-blocking sockets and `poll` for the timeout). Blocking calls are a safe state for the collector, as `sleep_ms` is. Built-ins rather than `extern` calls: the C FFI has no writable buffers or structs (`recv`, `sockaddr`). `tern/std/http.tern` (`import http`) is the HTTP/1.1 client on them (docs/LANGUAGE.md §14).

**Lists and errors.** `pop(l)` removes and returns the last item (an empty list is an error; compiled, `rt_list_pop` clears the freed slot so the collector does not keep its object alive). The prelude reports its errors (asserts, `slice` bounds) with `panic(msg)`. `str(x)` / `format` also take records, sum values and tuples (compiled: their print helper through `rt_show_via`).

Implementation notes: compiled `args()` reads the argc / argv that `_main`'s prologue saves (`bl _rt_args_init`, before the collector starts). `str(x)` of the less common types runs their `rt_print_<type>` with `stdout` pointed at a memory stream (under a lock). Strings carry no length (they are plain `char *` across the C boundary); `len`, `s[i]`, `s[a..b]` and `substr` get it from `rt_gc_strlen` (tern/rt_gc.c), which remembers the lengths of long (32+ byte) heap strings per thread, by address, and drops an entry when a sweep frees its string, so a loop indexing or slicing one long string is linear, not quadratic. Other operations (`+`, comparisons, `split` ...) still scan with `strlen`.

## Prelude library: sorting, collections, asserts; `tern.test`

`tern/std/prelude.tern` is tern source appended to the prelude (`datatypes.PRELUDE`): sorting (`sort`, `sort_by`, `sort_key`, `sorted`, `sorted_by`, `is_sorted`, `cmp_then`, `reverse`, `reversed`, `binary_search`, `binary_search_by`, `lower_bound`), list utilities (`copy`, `slice`, `concat`, `extend`, `index_of`, `has`, `list_eq`, `min_of`, `max_of`, `sum`, `range`, `zip`, `map`, `filter`, `fold`), `type Deque[a]` (`deque_*`), `type Heap[a]` (`heap_*`) and the asserts. API and examples: docs/LANGUAGE.md sections 21–22.

- **One algorithm, two implementations.** Sorting is a stable bottom-up merge sort (`_msort`: widths 1, 2, 4, ..., left run wins ties), the heap a binary heap (`_sift_up` / `_sift_down`). The compiler compiles the tern code. The interpreter runs the prelude as tern too, then replaces `_msort`, `_sift_up` and `_sift_down` with Python transcriptions (`Interpreter.merge_sort` / `sift_up` / `sift_down`) that call the comparator on the same pairs in the same order, so results agree even for equal keys and inconsistent comparators; `sort` / `sort_key` on ints, strings or NaN-free floats use Python's (stable) `list.sort`, which gives the same order since `<=>` is a total order there. Change one side, change the other (`tests/test_collections.py` compares them, and with Python references).
- **Names.** Public prelude functions call only `_`-prefixed helpers and builtins, so a program's own `map` / `sort` (which replace the prelude's) never change another prelude function. The compiler includes the prelude functions a program uses, transitively (`with_prelude`).
- **Positions.** Prelude code carries the file name `<prelude>`, and an error inside a prelude function is reported at the call that entered the prelude: the interpreter re-raises it there (`Interpreter.call`), compiled code leaves prelude call sites out of `_tern_pos_table` so `rt_error`'s frame walk passes them (`CodeGen.position_table`). Errors in a user callback (a comparator) keep their own position. So a failed `assert_eq` reads `4:10: assert_eq failed: Some(3) != Some(2)` in both.
- **Deque** is a ring buffer in a record `{ buf: list[a], st: list[int] }` (`st` = [head, length]); when full it grows by appending a copy of `buf` to itself, which makes the wrapped part contiguous. Popped slots keep their value until overwritten (a list has no empty slot).

**`tern.test`** (`tern/test.py`, also `python -m tern test`): discovers top-level `fn test_*()`, appends a dispatcher (`_tern_test_run`: for each name in `args()`, print a `@@tern-test start` marker, call the test, print a `pass` marker), and runs the file once with all selected tests as arguments, in the interpreter or as a native build. When a run dies inside a test (failed assert, runtime error, `exit`), that test is reported FAIL with the error and its output, and the program is run again with the remaining tests, so tests are isolated from each other's failures (not from shared state: top-level statements run once per run). `tests/test_tern_test_framework.py` checks the reports of both modes.

## Software numbers: tfloat, rational, decimal

Interpreted by `tern/numbers.py` and compiled to calls into `tern/rt_numbers.c`; there are no literals, so values come from constructor builtins.

| type | value | precision | rounding | shown as |
|---|---|---|---|---|
| `tfloat` | m × 3^e, m balanced ternary | 40 trits of mantissa, unbounded exponent | to nearest = dropping low trits; exact ties (only for denominators with a factor 2) go toward zero | `0t0.+ (~0.333333333333)`, `0t+.-0*3^-60 (~...)` when long; `=` instead of `~` when the decimal is exact |
| `rational` | p/q | exact | none; always reduced, q > 0 | `-3/2`, `2/1` |
| `decimal` | m × 10^e | 28 significant digits, unbounded exponent | round-half-even | `3.305`, `1e+40`, `-1.2e-13` |

- Each `+ - * /` computes the exact result and rounds it once, so results are correctly rounded. Values are canonical (no trailing zero digits), so `==` is plain value equality.
- `1/3` is exact as a tfloat (`0t0.+`); `1/2` is not (it is `0.+++...` truncated to 40 trits). `decimal(0.1) + decimal(0.2) == decimal(0.3)` is `true`.
- Comparisons return logic and `<=>` is a three-way trit, as for ints. `-x` negates. `%`, `&`, `|`, `<<`, `>>` are errors.
- Mixing any two numeric types in one operator is an error, as for int/float; convert explicitly.

Conversions: `tfloat(x)`, `decimal(x)`, `rational(x)` accept an int, float, tfloat, rational or decimal (rounded into the target type; `rational` is exact) or a string (`"0t+.-"`, `"-1.25"`, `"3e5"`, `"1/3"`). `decimal(float)` uses the float's shortest round-trip text, so `decimal(0.1)` is exactly 0.1; `tfloat(float)` and `rational(float)` use the float's exact binary value. `rational(a, b)` takes two ints. `int(x)` rounds to nearest with ties to even (like `int(float)`) and wraps to 40 trits; `float(x)` is the nearest f64.

Compiled code: a value is a pointer to a `num_t` (sign-magnitude bignum with 32-bit limbs, schoolbook multiply, Knuth division; no GMP). As in the interpreter, each operator forms the exact fraction and rounds it once, and printing reproduces `numbers.py` text exactly; `tests/test_compile_numbers.py` checks this differentially, with randomized programs for every type and operator. Known gaps: string arguments with non-ASCII whitespace or digits, and exponents beyond 1e±100000000 in strings, are "cannot parse" errors in compiled code.

**Digits** (`trit_at`, `with_trit`, `trit_weight`, `trit_len`, `tfloat_parts`, `tfloat_from_parts`; LANGUAGE.md §12): in
`numbers.py` and `rt_numbers.c` (portable C, no NEON). A compiled int is a binary int64 holding the value, so digit
access uses u = n + INT_MAX, computed modulo 2^64: it lies in [0, 3^40) < 2^64, and its ordinary base-3 digits are
n's balanced digits plus one, with no carries. `trit_at` is one division by a tabled 3^i and a `% 3`; `with_trit`
adds (t - d) 3^i to u (the result is always a valid 40-trit int, so there is no wrap); `trit_weight` counts digits
!= 1 of u's two 20-trit halves (32-bit divisions); `trit_len` compares |n| with (3^k - 1) / 2. `tfloat_parts` is
the stored canonical (m, e) as a tuple (m not divisible by 3, zero (0, 0)); `tfloat_from_parts` moves m's trailing
zero trits into e. `tests/test_trit_digits.py` checks them against `tvec_of` / `tern()` and compiled against interpreted.

## Packed trits and BitLinear

`load_trits(path)` reads a 2-D `.npy` of −1/0/+1 into a trit matrix stored in the (p, n) bit-pair encoding. `load_ints` / `save_ints` read and write int vectors. `matvec(W, x)` multiplies them without multiplies: AND + popcount over the 8 bit-planes of int8 activations (see `tensors.py`).

`uv run python -m phase0.check_tern` runs `examples/bitlinear.tern` on layer 0's q_proj from the trained `ternary-bitnet` run and checks that the integer outputs match MLX exactly.

## Batched products on the GPU (Metal)

`matmul(W, X)` is `Y = W X` for T vectors at once: `X` is an `ints` holding T int8 activation vectors back to back (token t at `[t*cols, (t+1)*cols)`), the result holds T output vectors the same way (length T × rows). `matmul_t(W, E)` is the transposed product `Wᵀ E` (training's backward pass): `E` holds T vectors of length rows, the result T vectors of length cols. T is `len / cols` (resp. `len / rows`); a length that is not a multiple is an error, as is a value outside int8.

| builtin | device |
|---|---|
| `matmul`, `matmul_t` | chosen by `TERN_DEVICE`: `cpu` (default), `gpu`, or `auto` (GPU when rows × cols × T ≥ 2²⁵, roughly T ≥ 57 at 768 × 768) |
| `matmul_cpu`, `matmul_t_cpu` | the NEON kernel per token, as `matvec_batch` (multicore, see below; `matmul_t_cpu` first transposes W on the CPU, every call) |
| `matmul_gpu`, `matmul_t_gpu` | the GPU; an error if there is no Metal device |
| `matvec` | NEON, or the GPU (as T = 1) under `TERN_DEVICE=gpu` |

All variants return the same integers, bit for bit (they are exact sums); the interpreter computes them with numpy for every variant. `tests/test_metal.py` checks GPU == CPU == numpy on awkward shapes, int8 extremes and every kernel instance.

How it works (`tern/rt_metal.m`, kernels in `tern/metal/matmul.metal`):

- **Lazy.** Every program links `rt_metal.o` with `-framework Metal -framework Foundation` (Accelerate already loads both at launch, so linking them costs nothing extra). At load time the runtime only installs the matvec hook; the device, queue, kernel library and pipelines are created at the first GPU call (~25 ms with the system's shader cache warm; ~0.7 s the very first time the source is compiled on a machine; the first dispatch then takes a few ms more). `TERN_METAL_LOG=1` prints initialization and per-call times (total, encode, GPU) to stderr.
- **Zero-copy.** The GPU reads the weights in their CPU layout (`trits_t.idx`, see `kernels.py`), reads the activations as the `ints`' int64 data and writes the int64 result straight into a fresh `ints`: no staging copies, no repacking, no weight cache. Apple Silicon's memory is unified, so the GPU reads and writes the CPU's pages directly; it only needs `newBufferWithBytesNoCopy` buffers that map them into its address space. Objects in the collector's heap (one 64 GB mmap'd reservation whose pages are never unmapped) use **persistent windows**: window i maps [base + i·256 MB, base + (i + 2)·256 MB), is made at its first use and kept, so every object up to 256 MB lies inside one, at an offset. Mapping costs time in proportion to the buffer's length (~25 µs per MB measured, paid at the first command that uses the buffer): a buffer per call cost 3-4 ms for a 64 MB tensor and its result, more than the kernels themselves; a window pays it once. Other memory (never-freed malloc blocks such as model weights, mmap'd `.npz` files, larger objects) gets a buffer per call over the whole 16 KB pages around the object (pointer rounded down, end rounded up, the object's offset passed as the buffer offset). The GPU touches only the object's bytes and the CPU waits for the command buffer, so neighbours on a shared page are unaffected. Waiting polls the command buffer's status for up to `TERN_GPU_SPIN_US` (20 ms) before blocking: a blocked thread is woken late when every core is busy.
- **Multiplication-free.** As on the CPU (T-MAC style): for each group of 3 columns and each token, a threadgroup builds the 27-entry table `t0·x0 + t1·x1 + t2·x2` in threadgroup memory with adds and negations, then each weight byte costs one lookup + one add per token; int32 accumulators (so cols ≤ 2²³), int8 range checked on the GPU. Kernel instances differ in tokens per thread, rows per threadgroup and a K split inside the threadgroup (summed through threadgroup memory); the host picks one by T (`TERN_METAL_CONFIG=i` overrides, for tuning).
- **Transposed.** `matmul_t_gpu` first rebuilds the idx layout of Wᵀ on the GPU (one thread per output byte, into a grow-only private scratch buffer), then runs the same kernel, in one command buffer.

`uv run python -m tern.bench_metal` times all four against each other. M4 Pro (20 GPU cores), µs per call including dispatch and synchronization, fastest single call / mean, best of 5 runs, **with an MLX training run using the GPU at the same time** (contention inflates the GPU means by 1.5-3×; the fastest calls are closer to an idle GPU):

| W shape (rows × cols) | T | W X: CPU NEON | W X: GPU | speedup | Wᵀ E: CPU | Wᵀ E: GPU | speedup |
|---|---|---|---|---|---|---|---|
| 768 × 768 | 1 | 5 / 7 | 134 / 326 | 0.04× | 265 / 277 | 133 / 409 | 2.0× |
| 768 × 768 | 16 | 92 / 98 | 197 / 503 | 0.47× | 341 / 356 | 200 / 338 | 1.7× |
| 768 × 768 | 512 | 2591 / 2742 | 955 / 1239 | 2.7× | 2808 / 2982 | 851 / 1281 | 3.3× |
| 2048 × 768 | 1 | 11 / 15 | 154 / 377 | 0.07× | 679 / 716 | 219 / 620 | 3.1× |
| 2048 × 768 | 16 | 263 / 310 | 404 / 1091 | 0.65× | 1146 / 1278 | 408 / 547 | 2.8× |
| 2048 × 768 | 512 | 9589 / 9822 | 1540 / 1894 | 6.2× | 10480 / 11145 | 1137 / 1366 | 9.2× |
| 768 × 2048 | 1 | 13 / 15 | 144 / 436 | 0.09× | 732 / 932 | 176 / 546 | 4.2× |
| 768 × 2048 | 16 | 221 / 229 | 283 / 511 | 0.78× | 879 / 1057 | 254 / 615 | 3.5× |
| 768 × 2048 | 512 | 6618 / 6731 | 2020 / 2461 | 3.3× | 7547 / 7856 | 1280 / 1692 | 5.9× |

Where each wins: one GPU round trip costs ~130 µs before any work (commit, schedule, wait; more under contention), so for a single token (`matvec`, autoregressive decoding) the single-core NEON kernel is 10-25× faster and `TERN_DEVICE=gpu` makes decoding slower. At T = 16 the CPU still wins. At T = 512 (prefill, training batches) the GPU wins 2.7-6×; the CPU numbers are one core, so a multi-core CPU matmul would narrow that. The Wᵀ E speedups at small T flatter the GPU: the CPU path re-transposes W on every call (~0.25-0.7 ms), which a cached transpose or a dedicated backward kernel (tern/rt_train.c) avoids.

## Running the whole model

`examples/forward.tern` greedily generates 20 tokens from the trained `ternary-bitnet` model, one token at a time with a KV cache (paths come from optional arguments: model, prompt, tokens out, logits out; defaults under `data/check/forward/`). The layer structure is written out in the language (norm → q/k/v → RoPE → attention → subln → o_proj → residual → norm → gate/up → SiLU · up → subln → down → residual); numpy-backed builtins do the vector work:

`load_model` (records with `.field` access), `row`, `rmsnorm`, `quantize` (→ `{ints, scale}`), `matvec` + `rescale` (the BitLinear), `fmatvec` (tied output head), `rope`, `attend`, `silu`, `argmax`, `save_floats`. Float vectors support elementwise `+ - * /`, with each other or with a float on either side (compiled: `rt_fvec_binop` / `rt_fvec_scalar`; the checker types `floats op float` as floats when both operand types are known at the operator, so in a generic function annotate the parameters).

`uv run python -m phase0.check_forward` exports the checkpoint to `data/check/forward/`, runs the program, and compares against MLX in float32: generated tokens position by position, and logits per step.

## Integer-only forward pass

`examples/forward_int.tern` runs the same model with no floating point at run time (I-BERT style): int32 Q16 residual stream, fused RMSNorm + absmax int8 quantization (`inorm`: integer sum of squares, exact integer square root, one division per vector), BitLinear as `matvec` + one integer multiplier and a rounding shift (`irescale`), int16 Q11 q/k/v with a Q14 cos/sin table (`irope`), integer softmax with an exp by shifts + cubic polynomial (`iattend`), a 65536-entry SiLU table (`isilu`), saturating `iadd` / `imul`, and an int8 tied head with per-row scales (`ihead` → int32 Q16 logits, `iargmax`). `load_imodel` reads the integer model; `save_int_rows` saves a list of int vectors.

The spec is `tern/intref.py` (numpy); the interpreter's builtins (`tern/intops.py`) call it, the compiled ones are `tern/rt_int.c`, and all three give bit-identical logits. Formats, ranges, overflow bounds and approximation errors: `docs/integer_spec.md`. `uv run python -m phase0.check_forward_int` exports the integer model to `data/check/forward_int/`, checks intref == interpreter == compiled, and reports tokens and validation loss against the float model (20 / 20 tokens, loss gap < 1e-4 nats).

### Batched, for training

`examples/train_forward_int_tensor.tern` runs B sequences of T tokens through the model at once with tensor ops
(`examples/int_tensor.tern`, below: "Tensors") and keeps the activation tape for the backward pass, then the
integer cross-entropy and its gradient p − onehot; it saves the tape with `save_ragged`. Spec
`tern/intref_train.py`; tape layout, formats and memory: `docs/integer_training.md`. `uv run python -m
phase0.check_train_forward_int` checks intref_train == interpreter == compiled on the 91M model, batched ==
token-by-token decode logits, and times batch shapes. (The batched builtins `iembed_seq`, `inorm_seq`,
`ibitlinear_seq`, ... that did this before are retired: "Retiring builtins" below.)

### Training loop (float-free)

`examples/train_int_tensor.tern` (the trainer: `examples/int_tensor_trainer.tern`, `train()`) trains the integer
model end to end with integers only: batched forward + tape, integer backward, int8 (default) or ternary
errors for every BitLinear's weight gradient and the integer trit update (`examples/trit_update.tern`), the
integer SR rule (`examples/int_params.tern`, docs/integer_params.md) for embedding / gains / scales (or the
earlier sign-SGD placeholder), evaluation and a `load_imodel` checkpoint (`save_imodel`), so
`examples/forward_int.tern` generates from it. The forward and backward are tensor ops (`examples/int_tensor.tern`)
with GPU entry points (`tgpu_*`, tern/rt_tensor_gpu.c); builtins it still uses: `load_u16`, `u16_len`,
`iupd_embed`, `iupd_gain`, `iupd_scale` (the placeholder rule), `save_imodel`, `iembed_get`, `iembed_put`,
`iset_scale`, `save_ragged`, `isat_count` (`tern/intops_step.py`, `tern/rt_int_step.c`). Spec
`tern/intref_trainstep.py`, init `tern/intref_init.py`; checks, runs and the MLX comparison: `uv run python -m
phase2.check_train_int {exact,train,mlx,generate}`; details and results: `docs/integer_trainer.md`.

### GPU batches: a training step in a few submissions

`gpu_batch_begin()` / `gpu_batch_end()` (`tern/rt_gpu_batch.m`, docs/gpu_training.md "Batches") queue the
trainer's GPU work into shared command buffers instead of running it call by call. Each batch-aware entry (the
`tgpu_*` of tern/rt_tensor_gpu.c; the C side: `tern/rt_batch.h`) checks `rt_batch_on()`, allocates its results,
opens an op (`rt_batch_op`: a status slot of 8 words and the call site's return addresses, plus the flag bit →
message pairs) and encodes its kernels: the ones in `tern/metal/iops.metal` (norms, RoPE, elementwise ops, 128-bit
`idot` sums, the trit update, range checks) or the entry points of `tern/rt_metal.m`, which take the batch's
command buffer (`cb_new`) and one shared compute encoder (concurrent dispatch, a buffer barrier before every
dispatch) and bind the op's slot for their flags and saturation counts. The first command buffer of a batch is
committed after 2 ops and later ones every 8, without waiting, so the GPU starts while the CPU encodes the rest.
`rt_batch_sync()` (called by the trainer runtimes' other builtins, by a tensor op that touches data the batch
writes, by `rt_error` through `rt_error_hook`, and when the status table or 1 GB of queued results fill up)
commits, waits, reports the first flagged op's error at its call site (`rt_error_traced`), adds the saturation
counts to `isat_count` and runs the deferred CPU work (the trit update's statistics and flip counts). Objects the
queued kernels use are GC roots until then (`rt_gc_extra_roots`), and views of memory outside the heap are
reused per range within a batch so Metal orders their users. `TERN_GPU_BATCH_PROF=1` runs one op per command
buffer and prints the GPU time per entry at exit.

## Tensors: `tensor[dtype, rank]`

First-class n-d arrays (docs/LANGUAGE.md §31), so model code needs ~25 general operations instead
of a builtin per model step. Files: `tern/tensor.py` (interpreter, the reference semantics, numpy),
`tern/rt_tensor.c` (compiled runtime), `tern/tensor_types.py` (the checker's type rules, mixed into
`Checker`, and the lowering, mixed into `CodeGen`), `tests/test_tensors.py`.

- **Types.** The ground type string `"tensor[int8, 2]"`: dtype and rank are static, the shape is a
  run-time property. Results that depend on an argument's dtype / rank (`reshape`, `@`, reductions,
  indexing, every binary op) are deferred constraints of kind `"tensor"` (argument types + result,
  rule name), solved once the arguments are known and copied per instance of a generic function
  like the other deferred constraints. Arithmetic `a op b` whose operand types are not known yet
  (e.g. a global read in a function, checked before the main code) is deferred the same way
  (rule `"arith"`): once one side is known to be a tensor it is a tensor op, otherwise both sides
  are unified as before (and still undecided at the end, they are). `Checker.determined` keeps a
  function monomorphic when such a pending result depends only on its environment. There are no
  traits yet: tensor operators are special-cased in `TensorChecker`; the rules (`tensor_rule`) are
  per operation and would move onto traits (`Add`, `MatMul` ...) as they are, with the dtype as an
  associated type.
- **Dtypes and Q formats.** trit (one int8 per element; packed (p, n) / T-MAC layouts are built
  only for the kernels and cached), ptrit (trits stored in the T-MAC kernel layout itself: stage C below), int8 / int16 / int32 saturating, int64 wrapping, qN (N = 1..31,
  int32 storage, value raw / 2^N; a separate dtype per N rather than an int dtype with a scale
  annotation, so `q * q` rescales by itself and mixing Q formats is a type error), float32 / float64.
  Integers are computed in int64 (or __int128 for division) and saturated / wrapped when stored.
  float32 ops are computed in double and rounded once, which is exactly IEEE float32 for + - * /;
  float reductions and float `@` round to float32 at every step (`#pragma clang fp contract(off)`:
  no FMA), matching numpy's float32 ops in the interpreter's sequential loops.
- **Values.** A `tensor_t` (`rt_tensor.c`): dtype, rank, size, data pointer, buffer, shape and
  strides (elements), rank ≤ 6. Views (index, slice, transpose, reshape of contiguous data) copy
  the header and share the data and the `tbuf_t` buffer header, which holds a write version and the
  packed-trit cache of the last 2-D trit view used in `@` (rebuilt when the view or the version
  changes). Results are fresh and contiguous, so aliasing is the same in both implementations
  (numpy views in the interpreter). Everything is GC-allocated (header scanned, payload atomic).
- **Elementwise engine.** An op is a job over the broadcast output shape: per operand byte strides
  (0 on broadcast axes); runs along the last axis are converted into int64 / double scratch rows of
  256, computed, and stored back with the dtype's saturation / wrapping / rounding. Calls above
  `TERN_PAR_MIN` split into fixed 16K-element chunks across `TERN_THREADS` workers
  (`rt_kernel_par`); chunk boundaries depend only on the shape. Errors (division by zero, nan in a
  cast, negative shifts) are checked before the workers start.
- **Reductions** split across rows only (each row is reduced by one thread in index order), so
  float sums are the same left fold for every thread count.
- **int128** (dtype code 7; exact wide sums, LANGUAGE.md §31 "Wide integers"). Chosen over a
  two-limb API (`tsum_wide` returning (hi, lo) plus limb compare / shift / divide / isqrt
  functions): the rule's quantities (a sum of squares, a Q8 mean square up to 2^70, its EMA, `r2 <<
  32`, the isqrt argument, `2^(24+S)`) are each one value in one dtype, so the existing ops (`shl`,
  `floordiv`, `isqrt`, `bitlen`, comparisons, `where`, casts) express the rule as written, with no new
  function names and no carry handling in tern code. The cost is kept small by restriction: int128
  ops run through one generic path (`wide()` in rt_tensor.c: the elementwise engine's broadcasting
  and threading, `seg_wide` loading each operand in its own dtype into `__int128`, `st_w` storing
  with wrap / saturation; Python ints in object arrays in tensor.py), are never fused and never go
  to the GPU (`fuse_kind` refuses int128 nodes and operands), and the ops that make no sense for
  them (`@`, floats / qN casts, files, iexp, to_ints, scatter_add, int128 indices) are errors in all
  three places. The one fast path is the wide sum: `tsum(cast(x, "int128"))` with x of a narrower
  integer dtype compiles to `rt_t_fused_reduce(prog of x, red = 4)` (an `u128` accumulator per row, x's
  chain fused, the same row-per-thread order) or `rt_t_reduce(x, 4)` for a leaf, so the int128 copy
  of x is never made. Tests: tests/test_tensor_wide.py (Python ints, ±2^127 extremes compiled ==
  interpreted, fused == unfused, `TERN_THREADS` 1 / 3 / 10, errors).
- **`@` dispatch.** `trit (m, k) @ int8 (k)` → `rt_matvec` (the T-MAC NEON kernel; `TERN_DEVICE`
  may route it to Metal), a transposed view of a dense trit matrix → `rt_matmul_t`, `trit @ int8
  (k, n)` → `rt_matmul` over the n columns; int8 / trit vector products → SDOT; other integer
  products → int8 limbs + SDOT or exact doubles per row (stage 5 below; `TERN_MM_LIMBS=0` /
  `TERN_MM_F64=0` at run time fall back to the threaded int64 loop, to compare); floats → a
  threaded loop summing over k in order. All give exactly the interpreter's integers / floats.
  Accelerate's sgemm is not used: its summation order is unspecified, so it would break
  bit-identity (an opt-in fast float path is future work). **On the GPU** (`t_matmul_gpu`, before
  the CPU paths; `TERN_DEVICE=gpu`: every integer product, `auto`: from the work M·N·K measured to
  win, `GPU_MIN_*`): a 2-D trit matrix (dense, or a transposed view of a dense one) with an int8
  matrix goes to the BitLinear kernels' host entry points `rt_matmul_gpu` / `rt_matmul_t_gpu`
  (the matrix-unit `mma_*` kernels, or `mm_*` for few tokens; the int8 operand is widened to int64
  vectors once), from 2^27; every other integer product (int8 / trit / int64 operands, batched with
  broadcast batch axes, rank-1 operands, any strides, so views are read in place and never copied)
  goes to `tmm` (tern/metal/tmm.metal, host `rt_tensor_mm_gpu`): 64 × 64 output tiles on the 8 × 8
  simdgroup float matrices, each int64 operand split into 13-bit pieces (12 / 8 bits when both
  are int64; the low pieces unsigned, the top one signed), so every product of two pieces is below
  2^20 and every float sum of a 16-element K slice below 2^24: exact in any order; the slice's
  sums are added as integers, shifted by the pieces' weights, into int64 accumulators (wrapping
  like the CPU). The number of pieces is taken per threadgroup and slice from the values loaded
  (a SIMD max of their bit lengths), so int16-sized attention values cost 2 × 2 passes, not 5 × 8;
  int8 × int8 runs 64 slices in float before each flush (|a b| ≤ 2^14). K is split over
  threadgroups (partial sums added by `tmm_sum`) when the output has too few tiles. `auto` from
  2^26 (int8 × int8) / 2^24 (int64) multiply-adds. Tests: tests/test_tensor_gpu.py
  (tests/gpu_tensor_mm.tern: awkward shapes, transposed / strided views, batches, int64 values at
  every piece boundary and over the whole range, int8 sums beyond 2^24; gpu == auto == cpu ==
  the interpreter, and the Metal log shows every kernel kind ran).
- **Fusion** (`TensorGen.maybe_fuse`). A tree of at least two elementwise ops (`+ - * / & |`,
  unary `-` / `rot`, `abs sign min max floordiv clamp rshr shl cast`) whose leaves are any other
  expressions becomes one program in `.data` (`[n_in, n_ins, input dtypes, {op, dtype, a, b, c,
  src dtype}...]`). The leaves are evaluated left to right (as unfused) and pushed; `rt_t_fused`
  checks every op's broadcast in program order, then runs the program over the output in runs of
  256 elements, applying each op to L1-resident scratch rows with the op's own dtype rounding /
  saturation, so the bits equal the unfused ops'. It never fails: on a zero divisor, a negative
  shift, nan into an integer, a broadcast mismatch or an empty result it returns NULL, and the
  generated code then runs the same ops one by one from the stacked leaves, each call labelled
  with its own operator's position, so the error (or the empty result) is exactly the unfused
  one. `TERN_FUSE=0` at compile time disables fusion.
- **Fused blocks** (`fused { ... }`, LANGUAGE.md §31; `TensorGen.fused_block`, `rt_t_fused_multi`). The parser
  makes the block a `P.Block(fused=True)` of lets, `assign` calls and a final value; the checker and the
  interpreter treat it as an ordinary block expression (that is the semantics). The compiler plans it in two
  phases: (1) which lets are fused (an elementwise tensor value, or a rand32, that nothing outside a fused
  context reads; a let read by a leaf, e.g. `shape(u)` or `u @ x`, or not read at all, is computed as an
  ordinary let), iterated to a fixed point, then the program built statement by statement (`FuseBuild`:
  shared let values memoized by node, so computed once; constant scalars deduplicated), with the outputs:
  final-tuple items that are elementwise expressions (FO_NEW), `assign(dst, v)` (FO_STORE into the leaf dst,
  with `mark` = the number of instructions before it), `tsum` / `tmax` / `tmin` (and `tsum(cast(x,
  "int128"))`) of elementwise expressions (FO_RED; outer reductions run after the pass on the small result);
  other items are compiled after the pass, reading the outputs through `CodeGen.preval`. (2) Code: the
  statements in order (ordinary lets bound, each fused statement's leaves evaluated and pushed), one call
  `rt_t_fused_multi(prog, sp, outs)`, and the fallback: the instructions op by op with each store at its
  mark (`rt_t_assign`), every op and store at its own source position. A block that cannot be one pass
  (an `assign` of a scalar, a leaf after an `assign` that reads elements, more than 64 inputs + ops) is
  compiled as an ordinary block. The runtime checks one iteration shape for all outputs (a store's
  destination must have it), and that a store's destination shares no buffer with an input unless it is the
  same view read only before the store's mark (and then the program has no op that can fail part way:
  division, isqrt, iexp, float casts, shifts by a non-scalar), else 0 and the fallback. Work items are the
  usual fixed 16K-element chunks; an integer reduction (exact: wrapping int64 / int128 sums, max, min) of a
  row split over items keeps each item's piece of the row it begins mid-row in `fz_part_t`, combined in item
  order afterwards (so a long rank-1 `tsum` uses every thread); float reductions use whole-row items
  (`fz_needs_rows`, also the hook for stores that must not split a row). On the GPU a block is one kernel writing every output (stores through their strides;
  `rt_t_gpu_fused` takes the output table). With integer reductions (also a plain `tsum` / `tmax` / `tmin` of
  a chain) the kernel is dispatched as threadgroups of TG (a power of two, 32..256, from the row length)
  threads, each threadgroup one tile of TG x V (V <= 16) elements of one row, thread t taking its elements t,
  t + TG, ... (coalesced); each thread folds its values per reduction (int64 wrapping sums, max, min, the int128
  sum as a lo / hi pair with carries), a tree over the threadgroup in threadgroup memory combines them, and
  one partial per (row, tile) goes to a buffer that the host folds per row in tile order: exact integer
  arithmetic, so the order does not matter and the bits are the CPU's. At most 6 accumulator words (int128: 2)
  per kernel; float reductions stay on the CPU. An element that fails (a negative shift, iexp of a positive
  value) skips the rest of its body (`continue`: every thread must reach the barriers) and sets the error flag:
  the CPU path then runs the pass and reports it.
- **int32 lanes** (`fz_plan`, `fz_exact`, `fz_op32`). The scratch rows are int64 for integers, so NEON processes
  2 lanes per instruction, and has no 64 x 64 multiply. When a pass is planned, every integer slot gets a value
  range: an input its dtype's (trit [-1, 1], int8 ..., int64 any, rand32 [0, 2^32)), a scalar input its value; an
  instruction the interval of its exact result from its operands' (`fz_exact`: + - * min max abs where clamp,
  shifts by a scalar, casts, comparisons [0, 1], ...), then its dtype's saturation (narrow) or wrap (int64: any). A
  slot whose range fits int32 is held in an int32 row (`lane`); an instruction whose operands are lanes and whose
  exact result fits int32 runs on them (`fz_op32`: plain int32 arithmetic that provably does not overflow, then
  the narrow dtype's clamp: the same integers as the int64 path), others run on int64 rows (`fz_op64`, the former
  loop), widening lane operands and narrowing a lane result; inputs are gathered straight into int32
  (`gather_i32`) and lane results stored from int32 (`store_i32`). So `cast(clamp(rshr(cast(a, "int32") * 300 +
  b, 4), -100, 100), "int8")` on int8 / int16 data runs entirely in int32, while `cast(x, "int64") * K` with an
  int64 gradient stays in int64 until a clamp brings it back into int32. `TERN_LANES=0` at run time turns it
  off (to compare). Measured (2048 x 2048, one thread, load 12-20, best of 9): an int8 / int16 chain of 5 ops
  3.7 ms vs 15 ms, an int32 where-chain 6.4 vs 17 ms, a trit-update-like block (two outputs + a count) 11 vs 27
  ms. Tests: tests/test_tensor_lanes.py (random chains over every integer dtype at its extremes, with lanes ==
  without == unfused == interpreted).
- **rand32 in fused passes**: a rand32 leaf is `rt_t_rand_lazy` (a header of dtype `D_RAND`: rand32's shape,
  element strides, no data, the key in its `tbuf_t`), gathered as lowbias32(index + key) with the index from its
  own strides (so it broadcasts like any input), on the GPU likewise; the fallback materializes it
  (`rt_t_rand_mat`). A chain with a rand32 and one op is fused (`rshr(rand32(..), 16) + x`).
- **GPU.** With `TERN_DEVICE=gpu` (≥ `TERN_GPU_FUSED_MIN` = 4096 elements) or `auto` a fused
  program of integer dtypes without division runs on Metal (`rt_gpu_lang.m` `rt_t_gpu_fused`): MSL
  generated from the program at first use (cached; `long` arithmetic with the same saturation /
  wrap / rshr helpers), one thread per output element, inputs read in place through their strides
  (persistent no-copy windows over the GC heap, see "Batched products on the GPU"), a failing
  element sets a flag and the CPU path takes over. Offsets are computed in 32-bit arithmetic: an
  input whose strides form one contiguous run over the output's axes (dense, a row or column
  broadcast, a scalar, a slice) is read at ((i / div) % mod) · stride, any other layout decodes
  the index axis by axis. (They were decoded with 64-bit division per axis and element before,
  which the GPU emulates: that, not the int64 multiplies, made a 2-op chain over 8M elements take
  2.6 ms of GPU time; now 0.84 ms.) **`auto`** runs a chain on the GPU when it has at least 2^18
  elements and elements × cost ≥ `TERN_GPU_FUSED_AUTO` (2^23), cost = the CPU's per-element work
  in add units: 1 per op, 3 per multiply, 8 per `iexp`, + 2 when an input or the result is narrower
  than int64. The GPU's time is ~0.12 ms + ~0.13 ns per element whatever the ops; the CPU's grows
  with them (examples/bench_tensor_gpu.tern, load 17: 2^20 elements, 4 adds 0.16 ms CPU vs 0.25 GPU,
  2 multiplies + 2 shifts 0.34 vs 0.27; 2^22 elements: adds 0.62 vs 0.61, multiply chains 0.93-1.24
  vs 0.66-0.70, int8 adds 0.74 vs 0.56). In the smoke trainer this sends the (N, V) head / loss
  chains to the GPU and keeps the (N, D) and attention chains on the CPU: median 122 ms per step vs
  153 with no fused chain on the GPU and 138 with a 2^20 threshold. Floats stay on the CPU (Metal's
  float division and conversions are not guaranteed to round like IEEE / numpy).
- **Measured** (M-series, a shared and busy machine, best of 3-5): a 4-op int64 chain over 4M
  elements 16 ms unfused → 6 ms fused (CPU, 8 threads) → 5 ms fused on the GPU before the
  offset and buffer-window fixes above (0.6-0.7 ms after). 768-element add: ~0.3 µs per op. The tensor forward pass
  (`phase0.check_forward_int_tensor`): 1.8-1.9x the time of the builtin version
  (`forward_int.tern`: ~1.4 ms vs ~2.8 ms per decode step on a quiet machine; fusion saves ~25%
  of the tensor version's time). The rest is op granularity: ~1000 small tensor ops per token
  (each a runtime call, allocation and dispatch) where the builtins do ~15 calls per layer.
- **Files.** `load_tensor` reads `.npy` (any rank, i1..i8 / u1..u4 / b1 / f4 / f8), `"f.npz#name"`
  (uncompressed zip entries, the file mmap'd once and kept: model weights load piece by piece)
  and `.t5` (`"f.t5#name"`); `save_tensor` writes `.npy`.

`examples/forward_int_tensor.tern` is the integer forward pass written with tensors; it produces
the same logits and tokens as `examples/forward_int.tern` bit for bit
(`tests/test_tensors.py`; on the 91M model `uv run python -m phase0.check_forward_int_tensor`).

**Stage 4: the integer training step with tensors.** New ops (all in `tensor.py`, `rt_tensor.c`,
`tensor_types.py`; `tests/test_tensor_ops.py`):

- `lt le gt ge eq ne` (functions: `==` / `!=` stay whole-tensor logic): 0 / 1 trit masks; values are
  compared exactly (a scalar is an int64 / float64 rank-0 tensor, not saturated into the dtype; the
  runtime's elementwise engine gathers each operand in its own dtype). `where(mask, a, b)`.
- `isqrt` (double sqrt, then corrected to the exact floor), `bitlen` (clz), `iexp` (the spec's
  integer exp, Q16 → Q30: `rt_ifast.h` iexp4 on 4 NEON lanes on the CPU, long arithmetic in MSL),
  `scatter_add` (exact int64 sums saturated once, float rows in index order; threads split columns,
  so the order never depends on them), `rand32` (the trainer's lowbias32 stream, threaded by index).
  All the elementwise ones fuse, on the GPU too except `isqrt`.
- **Fused reductions**: `tsum` / `tmax` / `tmin` of an elementwise expression compile to
  `rt_t_fused_reduce`: the program runs over whole rows (work items are row-aligned) and each run is
  folded as it is computed, so the elementwise result is never stored. Same bits as the unfused
  reduction (one thread per row, index order, float32 rounding at every add); on a failure NULL and
  the op-by-op fallback, as for `rt_t_fused`.
- `floordiv` by a divisor that is one value ≥ 2 along a chunk, of numerators ≥ 0 (softmax row sums,
  constants): `rt_ifast.h` `rdiv` (multiply-high, exact) instead of a divide per element.
- `@`: int8 / trit products whose summed axis is contiguous in both operands (`x @ transpose(w)`)
  use SDOT, four outputs per pass; int64 @ int8 rows read the int8 operand as is (no int64 copy).
- Checker: `abs` / `sign` / `min` / `max` of a still-unknown argument are deferred like arithmetic
  (rule `"over"`), so generic helpers (`max(x - 1, 0)`, `sign(a) * ...`) work on tensors.

`examples/int_tensor.tern` writes the batched forward with its tape, the loss, every backward op and
the error quantizers with these ops; `examples/train_forward_int_tensor.tern` (the forward) and
`examples/train_int_tensor.tern` (the whole trainer) use it. Bit-exact
(`uv run python -m phase2.check_train_int exact --prog tensor [--threads 1,2,4,10] [--devices
cpu,gpu,auto] [--err-dw 1]`, `tests/test_train_int_tensor.py`): the same log, all 71 model arrays and
all 28 trit-update state arrays as the reference, interpreted and compiled, for every thread count
and device, fused and unfused, int8 and ternary dW errors, both parameter rules. **Builtins kept** then:
`trit_update` / `trit_update_fused` / `train_state` (packed 2-trit accumulators and a u128 normalizer
in an opaque state, with a NEON kernel), which took the tensor gradients as `ints` (`to_ints`); tern code since
stage C, deleted since ("Retiring builtins"). The
integer SR parameter rule (formerly the builtins `param_update` / `pstate`) is tensor code,
`examples/int_params.tern`: its per-row and per-tensor normalizers (exact sums of squares, a Q8 mean
square up to 2^70 and its running mean, `isqrt(((r2 << 32) / c) << 8)`) are int128 tensors; the gains and
the per-tensor scales are batched as rows of one update each (a normalizer and a PRNG seed per row:
the builtin states' streams), the embedding is one (V, D) update; the clipping factor's exact sums of
squares too (no `idot` / `isat_shr`). Bit-exact (`tests/test_int_params_tensor.py` against
tern/intref_params.py at ±(2^31 − 1) gradients, row halving and doubling, both lag modes; the trainer
checks above). Speed (smoke step, 30 steps, 6 alternating runs, load 9–11, TERN_DEVICE=cpu): the params
section 3.15 ms with the builtin, 3.17 ms in tensors; with the tensor view's rebuild (the embedding now
stays a tensor: 0.28 → 0.06 ms) 3.43 → 3.23 ms. The embedding update is 6 passes over (V, D): the
wide sum of squares, v (int64), rand32, max |v| per row, P' straight to int8 (halving and clipping
from max |v|), max |P'| per row; the int128 normalizer ops on the V rows ~0.3 ms. Also
glue: `load_u16`, `load_imodel` / `save_imodel` / `iembed_get` / `iembed_put` / `iset_scale` (the
builtin model stays the master copy; the tensor view is rebuilt after each update, ~1 ms).

Speed, smoke preset (vocab 8192, D 128, 2 layers, F 352; B × T = 8 × 128), 30 steps, best of 3
interleaved runs (`TERN_TPROF=1` prints the sections; the builtin's from an instrumented copy of
`int_trainer.tern`), M4 Pro shared with other agents, load average 9–15 (another round under load
20–87 gave the same ratios, 1.4× / 4.7×):

| ms per step | builtin cpu | tensor cpu | tensor cpu, `TERN_FUSE=0` | builtin auto | tensor auto |
|---|---:|---:|---:|---:|---:|
| forward + head + loss | 15 | 39 | 90 | 11 | 50 |
| head backward | 99 | 83 | 70 | 8 | 100 |
| norm backward | 5 | 11 | 13 | 4 | 11 |
| attention backward | 4 | 18 | 25 | 3 | 20 |
| BitLinear backward (quantizers, dx, int8 dW) | 33 | 27 | 36 | 27 | 30 |
| trit update (+ `to_ints`) | 0.6 | 2.3 | 2.1 | 0.5 | 2.4 |
| other elementwise (SwiGLU, residuals, idot) | 5 | 17 | 18 | 4 | 18 |
| non-ternary params (+ scatter_add, `to_ints`) | 8 | 11 | 11 | 6 | 12 |
| tensor view of the model | – | 1 | 1 | – | 1 |
| **total** | **169** | **210** | **266** | **64** | **245** |
| steps/s | 5.9 | 4.8 | 3.8 | 15.5 | 4.1 |

Where it wins or ties: the BitLinear backward (SDOT `@` matches the T-MAC / outer-product kernels)
and the head backward on the CPU (the same exact int64 products; the int8 operand read as int8).
Where it loses: (1) the forward and loss make several passes over (N, V) int64 tensors where
`ihead_loss` does one fused pass per row (fusion stops at `@`, `let` and function boundaries, and the
dot products are a separate (N, V) int64 tensor); (2) attention: int64 general matmuls on
(B, H, T, T) and ~10 elementwise passes, against fused loops per (sequence, head); (3) many small
ops on (N) / (N, 1) vectors in the norms (each a runtime call, an allocation and a thread
dispatch), and saturation counts that are a separate pass from the clamp; (4) with `TERN_DEVICE=auto`
the builtins run the head, the head backward and the BitLinear products on Metal, while the tensor
`@` had no Metal route for int64 products, and the large fused integer chains it sent to the GPU
were slower there than on the CPU, so `auto` was slower than `cpu` for the tensor trainer (fixed
since, below). Fusion saves ~20% of the tensor trainer's time.

**With `@` on the GPU** (above: `tmm` and the BitLinear kernels; the fused-chain offsets, `auto`
rule and heap windows), the same preset, 30 steps, 5 rounds of all configurations alternated
back to back, medians (min in brackets), load average 8–12; "before" is the trainer as above
(main before this change), every run bit-identical (same log; at 30 steps cpu / auto / gpu models
71/71 and trit states 28/28 arrays equal to the builtin trainer's):

| ms per step | tensor cpu | tensor auto before | **tensor auto** | builtin cpu | builtin auto |
|---|---:|---:|---:|---:|---:|
| forward + head | 34 | 36 | 26 | | |
| loss | 8 | 7 | 7 | | |
| head backward | 88 | 76 | 17 | | |
| norm backward | 13 | 9 | 10 | | |
| attention backward | 20 | 14 | 13 | | |
| BitLinear backward (quantizers, dx, int8 dW) | 31 | 23 | 25 | | |
| trit update (+ `to_ints`) | 3 | 2 | 2 | | |
| other elementwise (SwiGLU, residuals, idot) | 20 | 14 | 16 | | |
| non-ternary params (+ scatter_add, `to_ints`) | 13 | 9 | 10 | | |
| tensor view of the model | 1 | 1 | 1 | | |
| **total** | **232** (167) | **188** (178) | **126** (115) | **154** (139) | **58** (54) |

Under load 25–41 (6 rounds): tensor cpu 363 (161), tensor auto 196 (120). The GPU now does the
head (int8 × int8, 1.1 ms vs 1.7 on the CPU), its backward (dh and dE, int64 × int8: 3.8 ms each
vs 25-27 ms) and the attention products (int64 × int64 batched: 0.26-0.41 ms vs 0.55-0.7). At the
smoke shapes the BitLinear products stay on the CPU in both trainers (0.04-0.15 ms per call against
0.2-0.4 ms on the GPU). What separates the tensor trainer from the builtin one now is op
granularity, not devices: the forward, loss, norm and attention steps as many small tensor ops
where the builtins run one fused loop.

**Stage 5: narrow dtypes.** `examples/int_tensor.tern` stores every tensor in the narrowest dtype that
provably holds it (the spec's widths, docs/integer_training.md, tern/intref_bwd.py), computes on
`cast(t, "int64")` inside one fused expression and casts back at its end, so int64 values exist only
in the fused pass's registers (narrow dtypes saturate per op; the casts keep each op exact):

| tensor | dtype | why it fits |
|---|---|---|
| residuals x, x_mlp, attention output, g = SiLU·up | int32 | sat32 in the spec |
| BitLinear inputs q (norms), quantized errors, q0 of the quantizers | int8 | absmax / [0, 127] |
| q, k, v, gate, up (Q11); SiLU and SiLU' tables | int16 | 16-bit outputs (checked at load: `bits`, table ranges) |
| int8 × trit / int8 × int8 sums (`cast(@, "int32")`) | int32 | ≤ 127·in; head ≤ 127·128·D (D < 2^17 checked) |
| scores (masked = −2^31: never the row max, iexp → 0), row max | int32 | ≤ 2^24·√hd |
| probabilities (Q15) | int32 | [0, 2^15]: 2^15 does not fit int16 |
| logits (Q16), dlogits (Q24) | int32 | sat32; ≤ 2^24 |
| gradients dx, dq, dk, dv, dP, quantizer input (Q24), x/rms in norm bwd | int32 | satc ±(2^31−1); ≤ √n·2^16 |
| SiLU table index gate + 32768 | int32 | [0, 65535] |
| u of `qerr8w` after its shift | int32 | ≤ 2^30 |
| norm a / rms, row sums S, rand32 draws, dS, `rshr(dl·e, 16)` (< 2^41), `rshr(dl·a, 16)` (< 2^32), dW G, dE, gain grads | int64 | wider than 31 bits (or token sums) |

New op support (interpreter semantics unchanged; `tests/test_tensor_narrow.py`):
- **`@` of any integer dtypes without int64 copies**: both operands split into int8 limbs (v = Σ l_j
  2^(7j), the top limb signed; per row of a as many limbs as its values need), the limb products by
  SDOT in int32 lanes, combined in uint64 — the exact wrapping result; or, per row, in doubles when
  K·max|a_row|·max|b| < 2^53 (every product and partial sum an exact integer, any order), chosen by a
  cost model (small K, many limbs). Rows too wide for either use the int64 loop. `TERN_MM_LIMBS=0` /
  `TERN_MM_F64=0` turn them off. The head backward (int64 × int8, 1G MACs each) went 65 → 13 ms.
- **`cast(a @ b, d)`** (d trit .. int32, integer product): one call (`rt_t_matmul_to`) that computes
  rows in int64 and stores them saturated, so no (m, n) int64 tensor is made (forward head: 32 MB
  instead of 64 MB per step). It is a leaf of a fused chain.
- **Fused passes over narrow data**: a widening integer cast is free (its slot is its operand's
  row), inputs constant along a run (scalars, (n, 1) columns) are gathered once per run, products of
  two slots whose values fit int32 are one 32 × 32 → 64 multiply, `rshr` / `shl` by a run-constant
  shift are one loop, and the final cast to the stored dtype is left to the store's saturation. The
  slot plan is made once per call. Typed reduction rows (int8 .. int64), so `tmax` of 8M int32
  logits is 0.5 ms single-threaded instead of 9.
- **`take`** threaded, typed copies of small rows (lookup tables) and indices of any integer dtype
  read in place (it was single-threaded with a `memcpy` per element and an int64 copy of the indices).
- RoPE in the program is one pass over whole rows (x·rc + swapped(x)·rs, the same integers) instead
  of two passes over strided half rows; `addc` counts and clamps a saturating sum in two passes over
  the int32 inputs without an int64 temporary.
- Fixed with it: the GPU `tmm` route computed batch strides of int16 / int32 operands from the
  original view instead of their dense int64 copy (wrong products for permuted views on `gpu` / `auto`).

Bit-exactness: `phase2.check_train_int exact --prog tensor` (log, 71 model arrays, 28 trit-state
arrays identical) under `TERN_THREADS` 1 / 4 / 10 × `TERN_DEVICE` cpu / gpu / auto and with `--err-dw 1`;
`tests/test_train_int_tensor.py`; the 30-step smoke logs equal the builtin's; and the ops at the edges
of their formats (int32 inputs at ±2^31, saturating gradients, int16 limits) against the spec with
equal saturation counts, interpreted and compiled.

Speed, the same smoke preset, 30 steps, 3 rounds alternated back to back (best), load average 9–13;
the builtin's sections from the instrumented copy of `int_trainer.tern` (same log):

| ms per step | builtin cpu | tensor cpu before | **tensor cpu** | builtin auto | **tensor auto** |
|---|---:|---:|---:|---:|---:|
| forward + head + loss | 12 | 37 | 23 | 10 | 22 |
| head backward (+ final norm) | 80 | 75 | 15 | 6 | 10 |
| norm backward | 4 | 11 | 9 | 4 | 8 |
| attention backward | 3.5 | 17 | 9 | 2 | 10 |
| BitLinear backward (quantizers, dx, int8 dW) | 28 | 27 | 24 | 21 | 21 |
| trit update (+ `to_ints`) | 0.5 | 2.4 | 2.2 | 0.5 | 1.9 |
| other elementwise (SwiGLU, residuals, idot) | 4.5 | 17 | 5 | 4 | 4 |
| non-ternary params (+ scatter_add, `to_ints`) | 6.5 | 11 | 10 | 6 | 9 |
| tensor view of the model | – | 1 | 1 | – | 1 |
| **total** | **139** | **199** | **98** | **54** | **87** |

(An earlier round at load 5–10: builtin 130, before 158, after 91.) On the CPU the tensor trainer is
now 1.4× faster than the builtin one (2× faster than before), from the head backward and fewer,
narrower passes; it still loses on the forward, norms and attention (many small ops per step where
the builtins run one fused loop per row / head).

Next: fusing across `let`s inside a function (the loss and the norms are chains of lets); a fused
clamp-and-count; a fusable `rand32`; an elementwise prologue in `tmm` (the head backward's `rshr(dl * ES, 16) @ E8`
computes its scaled operand in a separate 8M-element pass, 2-3 ms, and dE copies a transposed
64 MB operand first). Autodiff (out of scope so far): every tensor op is known to the compiler, so a
reverse-mode pass could record the op tree per function and emit the adjoint ops (each op's VJP is
again a tensor op: `@` → `@` with a transpose, `rshr` → `shl`/`rshr` of the incoming gradient,
`clamp` → a mask), with integer formats made explicit by the user (gradient Q formats are a
choice, as in docs/integer_backward.md), which argues for a `grad` that takes per-op format hints
rather than a fully automatic one.

**Stage A: the tensor trainer on the fused GPU primitives.** With `TERN_DEVICE=gpu` / `auto` the
tensor trainer calls the builtin trainer's fused Metal kernels through tensor-typed entry points
(`tgpu_*`: tern/rt_tensor_gpu.c, tern/tgpu.py; docs/gpu_training.md "The trainer written with
tensors"; LANGUAGE.md §19): BitLinear forward (`tgpu_bitlinear`), with the residual add
(`tgpu_bitlinear_res`) and the SwiGLU product (`tgpu_bitlinear_glu`), the whole BitLinear backward
(`tgpu_bitlinear_bwd`: both error quantizers, dx with its rescale and the q / k / v and gate / up sums,
the int8 dW handed to the trit update), attention forward / backward, head + loss and head
backward. Each routes like the builtin, widens its narrow inputs to the int64 the kernels read (one
vectorized pass, int64 tensors in place; the int8 BitLinear inputs once per norm, `Norm.q64`),
narrows the results, and returns "not done" (0 rows) whenever the GPU doesn't take the call, so the
tensor code below each attempt (unchanged on the CPU) computes the same integers. Bit-exact: `exact
--prog tensor` under cpu / gpu / auto, `--err-dw 1`, interpreted with `TERN_DEVICE=gpu`,
`TERN_TGPU_SKIP=2,3,5` (every k-th call falls back mid-run), `TERN_METAL_FUSE=0` (log, 71/71, 28/28;
tests/test_train_int_tensor.py); the smoke runs below and the 91M runs: every model and trit state equal
across both trainers and both devices (71/71 / 391/391 model arrays, all trit states).

CPU-side changes with it (they help both devices): elementwise / fused work items of 16K elements instead
of 64K (a (1024, 128) tensor ran on 2 threads: `norm_bwd` 0.9 → 0.55 ms, `inorm` 0.44 → 0.25 ms per
call); `norm_bwd` takes the forward norm's row shift and isqrt (`Norm.s`, `Norm.r`) instead of two passes
recomputing them; saturating ops store the clamped int32 result in one fused pass and count saturations
only if a cheap max over that result reaches the bound (instead of a counting pass over the int64 values
before every clamp); `to_ints` without a runtime call per element (1M elements 3.3 ms → 0.3 ms); trit
tensors decoded straight from the packed layout on all threads, the transposed weight copies made only
where the CPU backward needs them, and the model view keeps its constant tables (`refresh`): 1 → 0.3 ms
per step.

Speed: builtin vs tensor trainer, both compiled, alternated back to back (medians of 3–5 rounds, min in
brackets; every run's log, model and trit states identical), M4 Pro shared with other agents' jobs (one
of them on the GPU), ms per step (91M: s per step, including step 1's statistics pass):

| preset | load | builtin cpu | tensor cpu | builtin auto | tensor auto |
|---|---|---:|---:|---:|---:|
| smoke 8 × 128, 20 steps | 6–8 | 147 (143) | **76** (74) | **46** (45) | 51 (50) |
| smoke 8 × 128, 20 steps | 24–31 | 196 (135) | **93** (73) | 57 (48) | **54** (42) |
| smoke 16 × 256, 10 steps | 8 | | | 138 (136) | 140 (137) |
| smoke 16 × 256, 10 steps | 14–22 | 842 (832) | **323** (232) | 145 (142) | **134** (133) |
| 91M 16 × 256, 3 steps | 6–12 | 12.5 (11.8) | **4.4** (4.1) | 4.8 (4.7) | **2.5** (2.4) |

At a quieter moment (load 5, 3 rounds, smoke 8 × 128, before the model-view changes) auto was 38 builtin
vs 44 tensor: the per-step sections (`TERN_TPROF=1` against an instrumented copy of int_trainer.tern) were
equal or better on the tensor side for the loss, head backward, attention backward, elementwise and
parameter work, and behind on the forward (11 vs 9 ms: nine `inorm`s at four passes each and the
BitLinear rescales as separate fused passes, where the builtin runs one C loop per row), `norm_bwd`
(4.7 vs 3.8) and the BitLinear backward's widening passes (5.8 vs 4.4). Under load the tensor trainer's
multicore passes degrade less than the builtins' single-threaded loops. So: on the CPU the tensor trainer
wins everywhere (1.9–2.8×); with `auto` it is 2× faster at 91M (where the builtins' single-threaded CPU
parts weigh most), even at smoke 16 × 256, and ~10 % behind at smoke 8 × 128 on a quiet machine (ahead
under load). That remaining gap is CPU work the builtins do in one C loop per row (norms, RoPE, the
SwiGLU backward, idot): the GPU norms / RoPE / element ops / idot that the gpu-step work adds will each be
one more `tgpu_*` entry and one `if GPU` attempt in examples/int_tensor.tern.

**Stage B: the tensor trainer in GPU batches.** The tensor trainer now runs each step's forward and backward
(and each evaluation's forward) as one GPU batch (`gpu_batch_begin` / `gpu_batch_end`), as the builtin trainer did:

- **Every `tgpu_*` entry is batch-aware** (tern/rt_tensor_gpu.c): in a batch it checks shapes, opens an op and
  queues its kernels (the same as op by op), without routing by size (a batch always uses the GPU). New entries,
  only inside a batch, for the iops.metal kernels of the builtin trainer's batches: `tgpu_norm` (RMSNorm + int8
  quantization, → `{q, a, rms, q64}`), `tgpu_norm_bwd`, `tgpu_rope`, `tgpu_rope_bwd`, `tgpu_addc`, `tgpu_glu_bwd`
  (SiLU, the product's backward and SiLU' in one op), `tgpu_idot` / `tgpu_idot16` (into an ints element),
  `tgpu_sat32`, and `tgpu_trit_update` (examples/trit_update.tern's step on the ptrit storage and its
  row-major accumulators: `queue` / `finish`; `tu_update` got a row-major layout flag). examples/int_tensor.tern
  tries each first (`if GPU`), so outside batches nothing changes.
- **Narrow results without conversions.** The kernels compute in int64; a narrow result (int8 q, int16 q / k / v
  / gate / up, int32 residuals and gradients) is *pending* (`tbuf_t.wide`): it carries its int64 values, which the
  entries read directly, and a tensor op that reads its elements narrows them on the CPU first (in the int64
  buffer itself when the buffer is private). In the trainer nearly every such result (the whole tape) is only
  read by later kernels, so nothing is converted; a queued narrowing kernel per result cost ~1.5 ms of GPU time
  per smoke step.
- **Tensor ops and batches.** A tensor op finishes an open batch only when queued work writes an element it reads
  (the batch's results and in-place updates by address range, `rt_batch_writes`), or when it writes elements;
  other CPU work runs while the GPU works (the trit update's int128 normalizer, for instance).
- **Values a kernel cannot take.** Shapes are decided before queuing ("not done", after finishing the batch).
  Values a queued kernel flags (a rescale multiplier scale · a ≥ 2^44, head units ≥ 2^24, a gradient beyond
  int32 for the trit update) are a runtime error at the batch's end, where op by op the tensor ops compute them;
  none occurs in the trainer's formats in practice (TERN_GPU_BATCH=0 runs op by op).
- **Saturations** of queued kernels go to `isat_count()`; the trainer adds them to its own count.
- **Memory.** The step's forward and backward are one function (`grads`), so the tape is garbage before the
  parameter rule allocates: at 91M the heap stayed at ~15 GB instead of ~25 GB (the collector's target is twice
  what it finds live, and fresh pages the GPU writes cost page faults).
- Fixed with it: a batch op opened by a call whose kernels then did not take it (attention with head dims above
  128) stayed open after the sync, so the next host function queued into a finished batch.

Bit-exact: `phase2.check_train_int exact` under cpu / gpu / auto, with `--err-dw 1`, 3–5 steps, interpreted and
compiled (log, 71/71 model and 28/28 trit-state arrays); tests/test_train_int_tensor.py (also `TERN_GPU_BATCH=0`
and `TERN_TGPU_SKIP=3` inside batches); tests/gpu_tensor_ops.tern (tests/test_gpu_training.py): a trainer-like
layer forward and backward plus attention on given inputs, cpu == gpu op by op == gpu in one batch == auto ==
the interpreter on 11 awkward shapes and edge values (saturations counted alike, saturated logits and the head
backward's int64 fallback, head dot products beyond 2^24, every q·k pair 2^30, head dims 10–132).

Speed (both trainers compiled, `auto`, alternated back to back on the shared M4 Pro; ms per step, medians with
the runs in brackets; every run's log, model and trit states identical across the two trainers):

| preset | load | builtin (batched) | tensor before batching | tensor batched |
|---|---|---:|---:|---:|
| smoke 8 × 128, 20 steps | 3.6 | 24.5 | 41.0 | — |
| smoke 8 × 128 (pending results, lazy weights) | 4 | 20.5 | | 20.7 [20.3, 20.7, 21.4] |
| smoke 8 × 128 (+ conditional syncs, GPU trit update) | 7.6 | 22.2 | | 21.7 (1 round) |
| smoke 8 × 128 | 14–16 | 55.3 [66.1, 66.6, 55.3, 29.8, 30.0] | | **31.5** [80.5, 72.7, 30.1, 29.9, 31.5] |
| smoke 16 × 256, 10 steps | 3.5–3.8 | 73.8 | 118.8 | — |
| smoke 16 × 256 | 16–20 | 142.5 | | **132.1** |
| 91M 16 × 256, 3 steps (s/step) | 3.4–4 | 2.68 | 2.70 | — |
| 91M 16 × 256, 3 steps (s/step) | 12–20 | **3.88** | | 6.00 |

At smoke sizes the batched tensor trainer is at parity with the builtin one (both are bound by the same GPU
kernels: 13–14 ms of GPU work per 8 × 128 step, the head backward and the attention backward first) and ahead
under load. At 91M it was still behind in the last full measurement (taken before the first step's trit
updates moved to the GPU: that step's 14 CPU updates cost ~0.9 s of the 3-step average, and the int64
buffers of the GPU results raised the step's page faults, `sys` time 6–18 s vs 2–9 s); the 91M comparison after
that change could not be measured on the loaded machine (load 25–58). To do: re-measure 91M on a quiet machine.

**Stage C: packed trits (`ptrit`) and the trit update in tern.** A `tensor[ptrit, 2]` is a trit matrix stored
in the matmul kernels' own layout (LANGUAGE.md §31; `rt_tensor.c` "packed trits", `tensor.py`, `tensor_types.py`
`PTRIT_AWARE`; tests/test_ptrit.py), and the integer trit update is tern code on it (`examples/trit_update.tern`),
used by the tensor trainer (and the data-parallel step) instead of the C builtins `trit_update` /
`trit_update_fused` / `train_state` (since deleted: "Retiring builtins").

- **Layout: the kernel layout itself**, not a simple 2-bit / 5-per-byte format with a cached kernel copy. The
  storage of a ptrit tensor *is* a `trits_t` (rt.c `trits_from`: byte `((r / 64) groups + c / 3) 64 + r % 64` =
  13 + t0 + 3 t1 + 9 t2, 3 trits per byte, rows interleaved in blocks of 64, groups padded to 4), held in
  `buf->pk`. Why: the weights change every training step (the update writes them in place), and every consumer
  that matters reads that layout: the T-MAC matvec, the transposed walk (`matvec_t`), the Metal BitLinear kernels
  and (until it was deleted) the C trit update's NEON kernel. A separate simple layout would need its kernel copy rebuilt after every
  update (a repack of every weight per step) and the two copies kept in sync by version checks; with one layout there is nothing to sync and `packed(w)` / `to_trits(p)`
  share the storage with the builtins' `trits` values (the builtin model, `tgpu_*`, `save_imodel` see the tern
  update at once). The cost moves to element access: an element is a base-3 digit of a byte (decode by
  division / table, write by adding ±3^k), the layout is only for matrices (rank 1 = a row view of a 1-row
  matrix), and the other operations read a decoded copy. Density: 8/3 = 2.67 bits per trit (5 per byte: 1.6);
  memory is not the constraint (the int8 accumulators take 3x more).
- **Views** are windows of the matrix: per axis a direction (matrix rows or columns, in `stride[0..1]`) and an
  origin (the last two `stride` slots), so index, slice and transpose are views and `p[i][j] = v`, row assignment
  and the new `assign(dst, src)` (any dtype: in-place write into a view) write through. **Every other operation**
  gets the ptrit operand decoded into a fresh trit tensor first: the compiler inserts `rt_t_unpack` for each
  ptrit argument of a call not in `PTRIT_AWARE` (fused passes read and write it in place, below); the interpreter's builtins do the
  same (`tensor.unpk`), so results are `trit`, and no result aliases the packed storage in either. Decoding is
  threaded by rows (the existing `trit_dec` loop) and the whole-matrix encode by rows (`pk_encode`).
- **`@`** on a whole ptrit matrix or its transpose with int8 / trit vectors: below 32 vectors (64 for the
  transposed products) the table-lookup kernels on the packed bytes (`rt_matmul` / `rt_matvec`: T-MAC NEON,
  `rt_matvec_t`: the transposed walk, no transposed copy), on the GPU (`TERN_DEVICE=gpu`, `auto` from 2^27) the
  Metal BitLinear kernels on the packed bytes; for larger batches on the CPU SDOT on a decoded copy, laid out so
  the summed axis is contiguous (the matvec kernels build their tables per vector: at 1024 vectors SDOT is 3-4x
  faster; at 1-16 vectors the kernels are 2-10x faster than decoding + SDOT, examples measured at 128-768 square).
- **Accumulators: int8 tensors**, row-major, not packed. The update reads and rewrites every accumulator with
  arithmetic each step (decay multiply, reset, stochastic rounding, clip), so a packed 2-trit format (two per
  byte: 81 levels ≤ 256, or two ptrit planes) would add a decode and an encode pass per step to save 1 byte per
  weight; the builtin's state was int8 too (in the kernel's block-column order: the tern state is in the logical
  order, which is also what `acc_ints` reports). The state is a record `{acc: [tensor[int8, 2]], s: ints}`: the
  step stores its new accumulator tensor into the list (no copy); `s` holds t, flips, rms, K, S, the seed, the
  bias weight c and the running mean square r2.
- **The 128-bit normalizer**: int128 tensors of one element (main's `int128` dtype, above): Σ G² is one fused
  pass `tsum(cast(g * g, "int128"))` (G is range-checked first, so each G² < 2^62 is an int64), and the EMA,
  the bias correction `floordiv(shl(r2, 32), c)`, rms = `isqrt` and the (K, S) search (S from the bit lengths,
  then an exact int128 comparison) follow docs/integer_update.md exactly. (Before int128 reached main this was
  base-2^16 digit lists in tern over two exact int64 sums: same results, same speed.) ~20 µs per step for all
  14 tensors.
- **Per weight: one pass** (a `fused` block, LANGUAGE.md §31): W (ptrit, decoded per element in the pass), the int8
  accumulators A and G are read once; u = A (1 - γ) + floor(G K / 2^S) clamped to ±2^30, the new trits
  `w - (gt(u, TH) - lt(u, -TH))` (trit saturation is the clip), the moved mask, the new levels
  floor((u' + floor(r / 2^16)) / 2^16) clipped to ±4 (u' = 0 where the trit moved, r = rand32 computed in the pass:
  the spec's formula; `floordiv` by 2^16 is a shift) are computed in registers, A and W are written in place (W
  re-encoded into its packed bytes), and three side reductions come out of the same pass: max(G, -1 - G) per row
  (the int32 range check), Σ G² per row in int128 and the flip count. **Why one pass is exact**: the normalizer
  lags a step (docs/integer_update.md step 2): (K, S) come from the mean square through step t - 1, so this
  step's Σ G² is only needed afterwards (folded into r2 for the next step) and can be summed while the update is
  applied. Step 1 has no running estimate and folds its own statistics in first: a statistics pass (range check
  and Σ G²), then the update pass: **two passes on step 1, one from step 2 on** (as the C kernel). The range check
  moves after the update; a gradient outside int32 stops the program (`panic`), so the weights it wrote are never
  seen. (The clamp at ±2^30 instead of int32: the builtin saturates the pressure and then u to int32; any |u| >= 2^30
  is far beyond the threshold (level 2) and rounds to the clip (level 4), so trits and levels are the same; the
  narrower clamp keeps every value after it within int32.) `update_fused` materializes G = τᵀ (s ⊙ x) with `@`
  (the builtin computed it in tiles) and runs the same step. In a GPU batch the trainer queues the step on the GPU
  instead (`queue` / `finish`, `tgpu_trit_update`: the same one-pass rule as a Metal kernel).
- **ptrit in fused passes** (rt_tensor.c `pk_operand`, `gather_pk` / `scatter_pk`, `gather_pk8` / `scatter_pk8`):
  a ptrit operand is a *virtual pointer* (r << 32 | c) with strides (dr << 32 | dc) per axis, so the engine's
  iteration needs no special case; a leaf decodes the digits of a run (along a row: one byte per three columns,
  64 bytes apart, a 4-byte table write per byte), a store re-encodes them (a whole byte at once where the run covers
  its three trits, else digit by digit, read-modify-write). **Byte ownership**: three trits of one matrix row share
  a byte, so a pass with a ptrit store hands out work items of whole iteration rows (fz_needs_rows); a store whose
  iteration rows are matrix columns (a transposed view) would share bytes between rows and runs op by op instead.
  Within an item one thread goes through each row in column order, so the bytes it rewrites are its own and the
  result never depends on the thread count (the reductions are exact integer folds over fixed pieces).
- **Native kernels for fused programs** (`tern/fzk.py`): the engine runs a fused program one op at a time over
  scratch rows of 256 int64s (~0.25 ns per op and element); the update is ~25 ops, 5 inputs, 2 stores and 4
  reductions, so even as one pass that was ~3.5 ns per weight on one thread. The compiler now also writes each
  integer fused program as a C function (shipped in the assembly as comment lines, compiled once and cached:
  `fzk_object`), called by the engine per run (`fz_seg_k`): a 4-lane loop (clang ext vectors; `vmull_s32` for
  int32 × int32 → int64, which clang does not form by itself) plus a scalar tail, every op in registers with
  the engine's arithmetic, value ranges tracked per slot (literal constants and dtype bounds) so ops whose exact
  results fit 32 bits run in int32 lanes and saturations that cannot trigger are dropped; contiguous inputs
  and outputs are read and written in place, others through the engine's gathers and stores; reductions fold
  in the loop. tests/test_fzk.py checks random programs (every integer dtype, extremes, broadcasts, rand32,
  ptrit, stores, reductions, odd lengths) against the interpreter and the generic engine (`TERN_FZK=0`).
- **Bit-exact**: `phase2.check_train_int exact --prog tensor` under `TERN_THREADS` 1 / 4 × `TERN_DEVICE` cpu /
  gpu / auto, with `--err-dw 1`, 3-12 steps (log, 71/71 model arrays, 28/28 trit states identical to the
  reference, interpreted and compiled); tests/test_train_int_tensor.py; tests/test_ptrit.py: the tern update ==
  the spec tern/intref_update.py step by step (flips, trits, accumulators, stats) at odd shapes, gradients
  over the whole int32 range and a spike after small steps (saturating the pressure), interpreted, compiled with
  1 and 8 threads and with fused chains on the GPU; the 30-step smoke runs below give the same log and state file
  as before.

- **Speed.** The trit update alone (scratch micro-benchmark: the smoke preset's 14 BitLinears, 60 steps, gradients
  |G| < 2^16, the builtin timed without its `to_ints`; load 2-5, alternating, medians): C kernel `trit_update`
  0.39 ms per step (10 threads) / 0.46 (1 thread); tern one pass 0.64 / 1.02 (**1.6x** / 2.2x); before (main: ~9
  passes) 2.3-2.5 / 3.2. Steps of the work: one fused block (passes merged) 2.4 → 1.1 ms; work items sized by the
  program's length (small many-op passes on several threads) → 0.78; native kernels with 4 lanes, SMULL and the
  int32 levels → 0.64. What is left against the C kernel: per call ~25 µs of tern scalar work per tensor
  (the int128 normalizer, the (K, S) search, `fits` checks; ~0.1 ms for 14 tensors), and in the pass the int64
  pressure (G K, the variable shift, the clamp; the C kernel does those in 64 bits too) and the separate range
  check and Σ G² (the C kernel sums G² in its own NEON loop). In the trainer (smoke 8 × 128, 30 steps,
  `TERN_TPROF=1`, binaries of main and of this branch alternated, 5 rounds, every run's log, model and state
  file equal):

  | ms per step | load | main | one-pass update |
  |---|---|---:|---:|
  | step, cpu | 3-5 | 75.0 (73.1) | 68.9 (67.9) |
  | trit update section, cpu | 3-5 | 2.36-2.46 | 0.81-0.88 |
  | step, auto | 5 | 28.4 (28.2) | 28.0 (27.9) |
  | trit update section, auto | 5 | 0.18-0.27 | 0.17-0.20 |

  (cpu: the update section is the tern pass; the step also gains from the native kernels of the trainer's other
  fused passes. auto: the trainer queues the update on the GPU in its batches, `tgpu_trit_update`, so the section
  only queues it; the CPU pass is the cpu device's and the fallback.)

**The model as tensors.** `examples/imodel_tensor.tern` loads the integer model (.npz of `load_imodel`) as plain
tensors, BitLinear weights as ptrit (`load_tensor("m.npz#layers.0.q.codes", "ptrit", 2)`: packed once, then used
by `@` as they are), and saves it through tern/std/npz.tern: the same 71 arrays as `save_imodel`
(tests/test_ptrit.py; `of_builtin(M)` views a `load_imodel` model, sharing its trits). Compiled, saving the smoke
model takes ~0.1 s; interpreted, ~70 s per million elements (npz.tern builds the bytes and the CRC one element
at a time), so the trainer keeps `save_imodel` for now. The tensor trainer's model view already holds the packed
weights themselves (`packed(L.w)`: no decode per refresh, the update writes them in place). What keeps the
builtin model as the master copy: the fused GPU entries (`tgpu_bitlinear*`, `tgpu_bitlinear_bwd`) take a
builtin BitLinear record (they would take `(ptrit, scale)`: the ptrit storage is the `trits_t` they read, so
the C side is a field access); the parameter rule (examples/int_params.tern, tensor code now) still writes the
gains and scales back into the builtin model (`iset_scale`, the gains' ints) and the trainer views them as
tensors each step; and saving needs a native npz writer for tensors (e.g. `save_tensor("m.npz#name", t)`
appending an entry, plus 0-d arrays for the scalars, which numpy 2 needs as such) to be fast in the interpreter.

### Retiring builtins

The tensor trainer is the trainer; the builtin trainer (examples/int_trainer.tern, train_int.tern) and the
builtins only it, its kernel tests and its benchmarks used are deleted:

| removed | what replaced it |
|---|---|
| `iembed_seq`, `inorm_seq`, `ibitlinear_seq`, `irope_seq`, `iattend_seq`, `iattn_probs`, `ihead_seq`, `iloss_seq`, `ihead_loss` (tern/rt_int_train.c, 924 lines; tern/intops_train.py, 171) | the tensor ops of examples/int_tensor.tern and the `tgpu_*` entries; examples/train_forward_int.tern → train_forward_int_tensor.tern |
| `ibitlinear_res`, `ibitlinear_glu`, `ibitlinear_bwd` (rt_int_train.c, rt_int_bwd.c; tern/intops_fused.py, 53) | `tgpu_bitlinear_res`, `tgpu_bitlinear_glu`, `tgpu_bitlinear_bwd` (the same kernels) |
| `ice_bwd`, `ihead_bwd`, `iembed_bwd`, `inorm_bwd`, `isilu_bwd`, `imul_bwd`, `irope_bwd`, `iattn_bwd`, `iaddc`, `iqerr8`, `ierr_rescale`, `iqerr3` (tern/rt_int_bwd.c, 726 lines; tern/intops_bwd.py, 194) | examples/int_tensor.tern (`loss`, `head_bwd`, `scatter_add`, `norm_bwd`, `glu_bwd`, `rope_bwd`, `attn_bwd`, `addc`, `qerr8`, `err_rescale`, `qerr3`) and their `tgpu_*` entries |
| `iqerr8w`, `isat_shr`, `idot_into` (tern/rt_int_step.c, tern/intops_step.py) | `qerr8w`, tensor clamps, `dot_into` / `tgpu_idot` |
| the kernel tests tests/gpu_attn, gpu_head_loss, gpu_fused, gpu_train_ops, gpu_batch.tern; the benchmarks examples/bench_fused, bench_gpu_attn, bench_head_loss, bench_mma.tern | tests/gpu_tensor_ops.tern and tests/gpu_mma.tern on the `tgpu_*` entries (the same kernels); examples/bench_tgpu.tern |
| the trit update: `train_state`, `trit_update`, `trit_update_fused`, `trit_update_into`, `acc_ints`, `train_stats` and the `tstate` type (tern/rt_train.c: the NEON kernel `update_col64`, the multicore and fused-gradient drivers, the GPU-batch path of `trit_update_into`; tern/trainops.py), `bitlinear_backward_dp[_gpu]` (C update inside) | examples/trit_update.tern (`state`, `update`, `update_fused`, `acc_ints`, `stats`; `queue` / `finish` → `tgpu_trit_update` in GPU batches); `bitlinear_grad_dp[_gpu]` → `{dx, g}` + `U.update` (docs/data_parallel.md); the spec moved to tern/intref_update.py |

In all ~2,100 lines of C and ~420 of Python for the builtin trainer's ops; then the trit update: rt_train.c
1,178 → 750 lines, rt_dp.c 369 → 332 (it now stores the reduced gradient instead of updating), trainops.py
311 → 136 (its update math, 129 lines, became the spec tern/intref_update.py). `save_ragged` and `isat_count` (now the counter of the GPU
batches' saturations) moved to rt_int_step.c / intops_step.py; tern/tgpu.py computes its entries from the specs
(tern/intref*.py) directly. The specs tern/intref*.py stay: they define every op and are what the tests compare
against.

What remains in C, and why:
- **The GPU kernels and their host functions** (tern/metal/*.metal; rt_metal.m `rt_tmm_gpu`, `rt_bl_res_gpu`,
  `rt_bl_glu_gpu`, `rt_bl_bwd_gpu`, `rt_iattn_gpu`, `rt_ihead_gpu`, `rt_head_bwd_gpu`, `rt_gemm_gpu`;
  rt_gpu_batch.m `rt_bq_*`): the `tgpu_*` entries run them. tern-gpu-lang may port the iops kernels to tern behind
  the same host interface.
- **The trit update's GPU kernels** (`tu_part`, `tu_final`, `tu_update`: tern/gpu/iops.tern → iops_tern.metal,
  hand-written twin iops.metal; host rt_gpu_batch.m `rt_bq_tu_*`, entry `tgpu_trit_update`): the trainer queues its
  update in GPU batches through them (examples/trit_update.tern `queue`); they never used the C update. Their
  `rowmajor = 0` mode (the deleted C state's block-column accumulator order) is now unused.
- **The data-parallel gradients** (rt_dp.c, `bitlinear_grad_dp`): CPU threads (GCD) each running the serial
  kernels on a token shard, plus a GPU shard, reduced exactly; the update after it is the tern one.
- **The parameter rule** builtins (`pstate`, `param_update`): the trainer uses examples/int_params.tern;
  tests/test_int_params.py checks them against the reference.
- **Model I/O and the builtin model as master copy**: `load_imodel`, `save_imodel`, `iembed_get`, `iembed_put`,
  `iset_scale`; data: `load_u16`, `u16_len`; `save_ragged`; the placeholder rule `iupd_embed`, `iupd_gain`,
  `iupd_scale` (`--params 1`); `idot` (examples/trit_search.tern); `isat_count`.
- **The decode forward** (rt_int.c / intops.py: `inorm`, `irescale`, `irope`, `iattend`, `isilu`, `imul`, `iadd`,
  `ihead`, `iargmax`, ...): examples/forward_int.tern (generation, `check_train_int generate`, phase0 checks).
- **`matvec_t`, `outer_acc8`** (rt_train.c / trainops.py): tests/test_train_kernels.py, test_multicore.py,
  tests/gpu_mma.tern, tern/bench_train.py, and as GPU-batch entries (rt_gpu_batch.m). The data-parallel step
  does not call these builtins: its workers run the same kernels' serial raw loops (`rt_train_matvec_t_raw`,
  `rt_train_outer_*`) on their shards, which tensor `@` cannot express (`@` threads a whole product itself; the
  shards, the per-worker gradients and their fixed-order reduction are the data-parallel step). The `@` route is
  measured against it as the reference column of `python -m tern.bench_dp`.
- examples/int_gpu.tern (the tern GPU loops) stays as a `gpu parallel for` example, compared with the tensor ops
  by examples/bench_gpu_ops.tern (tests/test_gpu_training.py).

## Storage: 5 trits per byte (`.t5`)

Trit tensors on disk use the brief's storage encoding (`tern/storage.py`): five trits per byte, 3^5 = 243 of 256 states, 1.6 bits per trit. Trits are flattened row-major and grouped by five; a group is a little-endian base-3 number with digit = trit + 1, so `byte = Σ (tᵢ+1)·3ⁱ` (first trit least significant; `byte − 121` is the balanced value). The tail is padded with 0-trits; bytes 243–255 are invalid.

A `.t5` file is a container of named tensors: magic `TRT5`, u16 version (1), u16 reserved, u32 count, then per entry: u16 name length + utf-8 name, u8 ndim, u8 flags (bit 0: has scale), ndim × u64 shape, optional f32 per-tensor scale, u64 payload length, packed bytes. All little-endian. A single-tensor file has one entry named `""`.

`load_trits(path)` accepts `.t5` (by extension or magic) as well as `.npy`; for a multi-tensor file name the entry as `"model.t5#layers.0.attn.q_proj"`. `save_trits(path, W)` / `save_trits(path, W, scale)` writes a single-tensor `.t5`.

`uv run python -m phase0.export_t5` writes all 84 BitLinear layers of `ternary-bitnet` (codes and scales from `ternary_codes`, checked exactly on read-back) to `build/ternary-bitnet.t5`: 16.2 MiB, versus 324 MiB for the same weights in fp32 (20×) and 348 MiB for the whole fp32 safetensors.

## Packed trit vectors: `tvec`

A fixed-length vector of trits in the (p, n) bit-pair encoding of brief point 2 (+ = (1,0), 0 = (0,0), − = (0,1); (1,1) is never produced). Interpreted (`tern/tvec.py`, planes are Python-int bitsets) and compiled (`tern/rt_tvec.c`, NEON over 128 trits per instruction). Compiled layout: one allocation holding the header (`len, p, n, unique`) and then each plane as ceil(len / 64) 64-bit words (at least one), padding bits zero; kernels run NEON over word pairs and scalar 64-bit code on an odd last word, so a 64-trit vector is 48 bytes (64 after the collector's rounding; it was 112 with planes padded to 128 trits in separate blocks) and long vectors are as fast as before. The block holds no pointers except into itself, so it is allocated atomic (never scanned); `-v` gets its own scanned header pointing at v's planes. tvecs are values: element assignment rebinds the variable (see below).

| builtin / op | result |
|---|---|
| `tvec([t0, t1, ...])` | from a list of trits; element i is trit i |
| `tvec_of(n)` | the 40 balanced digits of an int, least significant first |
| `tvec_zeros(n)` | n `'0'` trits |
| `v[i]`, `tvec_get(v, i)`, `tvec_len(v)` / `len(v)` | trit at index i, length. Like lists: `0 <= i < len`, no negative indices, out of range is an error |
| `tvec_list(v)`, `tvec_int(v)` | back to a list of trits; to an int (trit i weighs 3^i, trits past the 40th dropped) |
| `a & b`, `a \| b` | trit-wise min / max (Kleene AND / OR); lengths must match: `p = a.p & b.p, n = a.n \| b.n` and dually |
| `-v` | trit-wise negate: swaps the planes (the compiled version just swaps two pointers) |
| `a == b`, `a != b` | whole-vector equality, logic `true` / `false`. Lengths must match (different lengths are an error, as for `&` / `\|`, rather than `'-'`). Compiled: NEON XOR of both planes, 128 trits per step, padding masked off, stops at the first differing chunk. `<=>`, `<`, `<=`, `>`, `>=` are errors: trit vectors have no natural order |
| `rot v` | trit-wise `-` → `0` → `+` → `-`: `p = ~(p \| n), n = p` |
| `tvec_count(v, t)` | how many trits equal t (popcounts) |
| `tvec_dot(a, b)` | the int dot product sum a[i]·b[i] of equal-length vectors: popcount(a.p & b.p) + popcount(a.n & b.n) − popcount(a.p & b.n) − popcount(a.n & b.p), NEON `cnt` per 128 trits, no multiplies (`examples/algorithms/similarity_search.tern`) |
| `tvec_all(v)`, `tvec_any(v)` | Kleene AND / OR over the whole vector as logic (they are truth reductions; `true` / `false` for an empty vector). Elements stay trits: `v[i]`, `tvec_get`, `tvec_list`, `tvec_count(v, t)` and `tvec([...])` use trits |
| `tvec_hamming(a, b)`, `tvec_agree(a, b)` | positions that differ: popcount((a.p ^ b.p) \| (a.n ^ b.n)); positions equal and nonzero: popcount((a.p & b.p) \| (a.n & b.n)). Equal lengths ("tvec_hamming() on tvecs of lengths 3 and 4"); compiled like `tvec_dot` (NEON `cnt`, u16 pairwise accumulation) |
| `tvec_sum(v)`, `tvec_find(v, t)` | popcount(p) − popcount(n); the first index of t or -1 (as `find` on strings): count-trailing-zeros of the first nonzero word of p, n or ~(p \| n) (the last word masked to the live bits) |
| `tvec_concat(a, b)`, `tvec_repeat(v, k)` | a's words copied, b's ORed in shifted by a.len (`or_shifted`: word j lands in words off/64 + j and the next); repeat makes one copy and then doubles the filled prefix in place (`or_shifted` from the result into itself, k ≥ 0, length ≤ INT_MAX) |
| `tvec_reverse(v)` | words in reverse order, each bit-reversed (`RBIT`), then shifted down in place by the padding 64·words − len (`shift_plane`) |
| `tvec_rotl(v, k)`, `tvec_rotr(v, k)` | result[i] = v[(i ± k) mod len], k any int reduced mod len (empty stays empty): `shift_plane(v, k)` for v[k..len], then v[0..k] ORed in at len − k. All builders return new vectors (never the argument), so they borrow their arguments for copy-on-write |

| `v[lo..hi]` | a new tvec of trits lo ≤ i < hi; `0 <= lo <= hi <= len` (else "slice 2..5 out of range for length 4"), empty allowed. Compiled: each plane is shifted right by lo, two 64-bit words per NEON `USHL` pair (`(w[k] >> s) \| (w[k+1] << (64 - s))`, the shift by 64 giving 0 so word-aligned slices need no branch), then the tail past the new length is masked |
| `v[i] = t` | rebinds the variable v (value semantics, below) |

Shown as `<tvec LEN:digits>` with index 0 first, e.g. `tvec_of(19)` is `<tvec 40:+0-+000...0>`; more than 64 trits print the first 64 followed by `...`.

**Element assignment: value semantics, copy-on-write.** tvecs are values: `v[i] = t` means `v = <v with trit i replaced>` and never changes another variable, a list element or a caller's argument, even one that shares v's bit planes (`-v` swaps plane pointers). The interpreter does exactly that (a new `TVec`, the variable rebound). It must be a plain variable (`xs[0][1] = '+'` is an error "tvec element assignment needs a variable"), and it is not allowed in a `parallel for` body. Compiled code avoids the copy per write with a `unique` word in `tvec_t`: `rt_tvec_set(v, i, t)` copies the planes unless `unique` is set, sets it on the copy, writes the trit and returns the tvec, which the compiler stores back into v's slot (register, stack, global or closure box). `unique` means "this variable's cell holds the only reference to this tvec and its planes". Only `rt_tvec_set` sets it, and the compiler clears it (`str xzr, [x0, #24]`) on every load of an element-assignment target variable that may keep a reference: `let w = v`, `-v`, arguments, returns, list elements, `match` subjects (a closure that captures v shares its cell, a heap box, so it needs nothing). Loads that only read (`v[i]`, `v[a..b]`, `& \| == != rot`, `len`, `print`, `tvec_*` builtins) don't clear it (`tvec_borrows` in compiler.py). So a loop that fills a tvec copies once and then writes in place; taking an alias mid-loop costs one more copy at the next write.

**No ordering.** `<`, `<=`, `<=>` stay errors: trit 0 is the least significant digit (`tvec_int`), so a lexicographic order from index 0 contradicts the numeric order of the same digits, and neither is obviously "the" order; use `tvec_int(a) <=> tvec_int(b)` (≤ 40 trits) or an explicit loop.

## Memory: garbage collection (compiled)

Compiled programs free memory automatically with a conservative mark-and-sweep collector (`tern/rt_gc.c`, linked by `build()`). Roots are the native stack (callee-saved registers spilled with `setjmp`) and the program's global slots, which the compiler brackets with `_tern_globals_start` / `_tern_globals_end` and registers via `rt_gc_init` at the top of `_main`. Any word that points into a live object (interior pointers included) keeps it alive. The heap is a reserved address range of 16 KB pages: small objects in size-classed pages, big ones in page runs; a collection runs when the heap in use reaches max(8 MB, 2 × live, live + 3 × scanned live) after the last collection, where "scanned" is the live bytes of objects that hold pointers (marking costs time in proportion to them; pointer-free strings, vectors and tensors cost nothing to mark, so they get only 2 × live; `TERN_GC_GROWTH=g`: live + (g − 1) × scanned, default 4; 2 restores plain 2 × live; `TERN_GC_MAX_MB=m` caps that target at m MB, but at least live + 8 MB: the default in WebAssembly is three quarters of its fixed heap block), and swept pages are reused rather than returned to the OS. Marking pops objects from its stack into a 16-entry FIFO that prefetches each one's first line, and finds a pointer's slot with a per-class reciprocal multiply instead of a division. `TERN_GC_STATS=1` prints collections, bytes allocated, live, the heap high-water mark and the time spent marking and sweeping; `TERN_GC_HUGEPAGES=1` (Linux) asks for transparent huge pages for the heap.

Runtime code (rt.c, rt_tvec.c, and new runtimes such as number types) allocates language-visible objects with:

| call | memory |
|---|---|
| `void *rt_alloc(size_t n)` | zeroed; its words are scanned for pointers (lists, records, closures, boxes, headers that point elsewhere) |
| `void *rt_alloc_atomic(size_t n)` | not zeroed, never scanned: pointer-free payloads (float / int data, trit planes, strings); pointers into the object itself are fine |
| `void *rt_alloc_atomic_zeroed(size_t n)` | zeroed, never scanned |

Memory from `malloc` is not scanned: a malloc'd block must never be the only reference to a collected object. Pointer-free runtime caches (matvec scratch, RoPE tables) and model weights (`load_model`'s trit tables and embedding, loaded once) stay malloc'd. `TERN_GC_STRESS=1` collects on every allocation (for testing); `TERN_GC_STATS=1` prints collection counts and the heap high-water mark at exit. The interpreter relies on Python's memory management.

**Per-thread allocation caches.** A single-threaded program allocates straight from the global per-class free lists, without locks or atomics (the common case is inlined into `rt_alloc`). Once a task has been spawned, every mutator thread has its own cache: per size class (scanned / atomic), a free list of slots that belong to it alone. A small allocation pops that list: no lock, no atomic, no bitmap write; only a relaxed load of `rt_gc_stop`, so allocating code still stops promptly for a collection. When the list is empty the thread takes the heap lock and refills it with a whole page: the next page the last sweep left partly free (the sweep threads each such page's dead slots into a list of its own and queues the page per class) or a fresh one. The page's list becomes the cache and all of its allocation bits are set with a few word writes (every slot is either in use or on that list), so no other thread can hand those slots out and the critical section is O(1) per page (e.g. 1024 allocations of the 16-byte class, 341 of 48 bytes). Large objects (over 8 KB) are allocated globally under the lock, as before. Bytes handed out from a cache are counted in a per-thread counter that is merged into the global count (which triggers collections) on every slow-path allocation, so the trigger sees allocation at most a page late per thread and class; with several threads the minimum heap target is 8 MB per thread (up to 64 MB), which cuts the number of stop-the-world pauses. A collection is still stop-the-world: before marking, the collector empties every thread's cache, clearing the allocation bits of the cached slots, so they are free (not counted live, a stale pointer to one cannot retain it, and a page whose slots were all cached is freed whole), and the sweep rebuilds the free lists; a thread that exits gives its cache back to the global free lists. Under `TERN_GC_STRESS=1` every allocation takes the slow path and collects, and a refill takes two slots, so each collection also empties a non-empty cache (a missed flush is caught by the stress tests). Measured with 10 tasks building lists, strings and records: 8x the throughput of the global-lock allocator. Not GC: `str(int)` / `str(float)` go through `snprintf`, which takes a process-wide libc locale lock, so tasks formatting numbers in a hot loop still contend there.

## Training kernels: the BitLinear backward pass

Builtins for float-free training of y = W x (W: out × in trits, x: int8 per token, T tokens), in `tern/rt_train.c` (NEON intrinsics) and `tern/trainops.py` (numpy reference, bit-exact; `tests/test_train_kernels.py`). Token batches are flat `ints`, token-major.

| builtin | result |
|---|---|
| `matvec_batch(W, X)` | Y[t] = W X[t] for T tokens (the forward kernel once per token) |
| `transpose_trits(W)` | Wᵀ as a new trits value (×2 weight memory) |
| `matvec_t(W, E)` | dX[t] = Wᵀ e[t], int8 e, walking W's forward layout transposed (no copy) |
| `outer_acc(E, s, X)` | dW = Σ_t s_t e_t ⊗ x_t (out × in, row-major), E: trits T × out, s: int per token, X: int8 |
| `outer_acc8(E, X, out)` | the same with int8 errors (no scale), via SDOT: **uses multiplies**, a comparison point |
| `trits_ints(W)` | inspection: the trits row-major |

The integer trit update is tern code, `examples/trit_update.tern` (docs/integer_update.md; its C builtins
`train_state`, `trit_update`, `trit_update_fused`, `acc_ints`, `train_stats` are deleted: "Retiring builtins").

**dx = Wᵀ e.** Two routes: a transposed copy in the lookup layout fed to the forward kernel (same speed as the forward pass), or `matvec_t`, which decodes each index byte into ± masks with TBL and accumulates (e & plus) − (e & minus): the reduction runs across bytes, so no table trick, and it is ~5× slower. Keep the copy if 2 bits/weight more memory is acceptable.

**dW = Σ s_t e_t ⊗ x_t.** For input column c, dW[:, c] = Eᵀ(out × T, ternary) · v_c with v_c[t] = s_t x_t[c]: Eᵀ is packed like a forward weight matrix (3 tokens per index byte, rows in blocks of 64), v_c is split into balanced base-16 digits (2 when all s·x fit int8, 4 for int16) and each column is the forward kernel over T/3 groups, with int32 output tiles of 64 rows. The data-parallel step (tern/rt_dp.c) runs this kernel per token shard and reduces the tiles exactly.

`uv run python -m tern.bench_train --threads 1` (single thread, M4 Pro; GOPS = 2·out·in·T / time):

| kernel | 768×768 T=1 | T=16 | T=512 | 2048×768 T=512 | 768×2048 T=512 |
|---|---:|---:|---:|---:|---:|
| forward W x | 4.8 µs (245) | 75 µs (251) | 2.48 ms (244) | 5.88 ms (274) | 6.31 ms (255) |
| dx: Wᵀ copy + forward kernel | 4.8 µs (247) | 79 µs (240) | 2.41 ms (251) | 6.72 ms (240) | 5.65 ms (285) |
| dx: `matvec_t` (walk) | 26 µs (45) | 359 µs (53) | 11.4 ms (53) | 31.6 ms (51) | 26.8 ms (60) |
| dW: `outer_acc` (int8 x) | 180 µs (6.6) | 198 µs (95) | 2.16 ms (280) | 6.07 ms (265) | 5.73 ms (281) |
| dW: `outer_acc`, int16 s·x | 283 µs (4.2) | 315 µs (60) | 4.31 ms (140) | 11.5 ms (141) | 11.3 ms (142) |
| dW: `outer_acc8` (SDOT) | 95 µs (12.5) | 93 µs (202) | 1.52 ms (396) | 4.55 ms (354) | 4.18 ms (385) |

At T ≥ a few hundred tokens the ternary dW kernel runs at the forward kernel's rate; at small T every dW kernel is bound by writing out·in outputs (~0.3 ns per weight). (The deleted C update added ~20% on top at T = 512, ~0.7 ns per weight.)

### Multicore kernels (`TERN_THREADS`)

The integer kernels split their work across CPU cores with GCD (`rt_kernel_par` in `tern/rt.c`), and the results are **bit-identical to the single-threaded run for every thread count**: items are independent (disjoint outputs, private scratch), and every statistic is an exact integer sum kept per item and added in item order over item boundaries fixed by the shape (at most 64 chunks), never by the thread count. No reduction saturates. What is split:

| kernel | items |
|---|---|
| `matvec` (and `matmul_cpu`) | ranges of 64-row blocks (the lookup tables are built once, then shared) |
| `matvec_batch` | token ranges (T ≥ 4 × threads, private tables), else (token, row-block range) pairs |
| `matvec_t` | ranges of 3-column groups of dX |
| `outer_acc`, `outer_acc8` | input-column ranges / 4-row output ranges |
| `ihead`, `fmatvec` (output heads) | 256-row ranges |
| `iattend` | heads (only with many cached keys) |

- `TERN_THREADS=n`: worker threads (default: the number of performance cores, `hw.perflevel0.physicalcpu`); `TERN_THREADS=1` is exactly the old single-threaded code path.
- A call runs on one thread when its estimated single-thread time is below `TERN_PAR_MIN` ns (default 50000): waking GCD workers costs ~5-20 µs, more on a loaded machine, so decode-time `matvec` (T = 1, ≤ 33 µs) stays single-threaded, and mid-sized calls use about one worker per 25 µs of work. `TERN_PAR_MIN=0` parallelizes every call (`tests/test_multicore.py` runs every kernel at 1, 2, 3, 4 and 8 threads that way and compares all outputs byte for byte).
- Worker threads never allocate from the GC heap or touch GC state (the calling thread keeps the objects alive and, like during any serial kernel, is not at a safepoint until the call returns). A kernel called inside another kernel's item, or on a thread that called `rt_kernel_serial(1)` (data-parallel training workers), runs inline on that thread.

`uv run python -m tern.bench_train --threads 1,10 --runs 3` (best of 3; M4 Pro, 10 performance cores, measured on a **heavily shared machine**: load average 56-69 on 14 cores, so single-call figures vary ±30% between runs; calls under the 50 µs threshold, marked serial, run single-threaded at any setting). ns per call, 1 thread → 10 threads (speedup):

| kernel | 768×768 T=1 | T=16 | T=512 | 2048×768 T=512 | 768×2048 T=512 |
|---|---:|---:|---:|---:|---:|
| forward W x (`matvec_batch`) | 11 µs (serial) | 168 → 103 µs (1.6×) | 5.46 → 0.67 ms (8.2×) | 10.7 → 1.57 ms (6.8×) | 10.8 → 2.09 ms (5.2×) |
| dx: `matvec_t` (walk) | 58 µs (serial) | 787 → 139 µs (5.7×) | 25.1 → 2.50 ms (10×) | 58.0 → 8.71 ms (6.7×) | 56.6 → 8.36 ms (6.8×) |
| dW: `outer_acc` (int8 x) | 400 → 79 µs (5.1×) | 431 → 93 µs (4.6×) | 4.74 → 0.63 ms (7.6×) | 11.9 → 2.49 ms (4.8×) | 11.2 → 3.34 ms (3.3×) |
| dW: `outer_acc8` (SDOT) | 210 → 64 µs (3.3×) | 210 → 57 µs (3.7×) | 3.55 → 0.51 ms (7.0×) | 9.24 → 2.30 ms (4.0×) | 8.15 → 2.19 ms (3.7×) |

Decoding (one token at a time) is dominated by T = 1 matvecs of 5-30 µs, which stay single-threaded; only the output heads (`fmatvec`, `ihead`, parallel before this change too) and long-context `iattend` split. Same machine and load, best of 8 runs: `examples/forward.tern` 326 tokens/s at `TERN_THREADS=1`, 523 at 10; `examples/forward_int.tern` 450 → 535 tokens/s.

## Calling C: `extern` (unsafe)

```
extern fn cos(x: float) -> float                     # libSystem: libc + libm
extern "m" fn pow(x: float, y: float) -> float       # -lm, ctypes find_library("m")
extern "/abs/path/libfoo.dylib" {                     # a path: linked directly, loaded by that path
    fn mix(a: int, b: float, c: int, d: float) -> float
    fn box_new(v: int) -> ptr
    fn box_free(p: ptr)                               # no `->`: void, returns unit
}
extern framework "CoreFoundation" fn CFAbsoluteTimeGetCurrent() -> double
```

The one place types are written: every parameter and the result need one. The compiler emits `bl _name` with AAPCS64 registers (integers and pointers in x0..x7, doubles in d0..d7, numbered independently, so `mix(long, double, long, double)` takes x0 d0 x1 d1) and adds `-l` / the path / `-framework` to the link; the interpreter calls the same function through ctypes with the same conversions and checks.

| FFI type | tern type | C | boundary |
|---|---|---|---|
| `int`, `int64` | int | int64_t | argument passed as is; a result outside the 40-trit range is an error (not wrapped) |
| `int32`, `uint8` | int | int32_t, uint8_t | argument out of range is an error; result sign / zero extended |
| `float`, `double` | float | double | |
| `float32` | float | float | rounded to f32 on the way in, exact on the way out |
| `bool`, `logic` | logic | bool | `unknown` as an argument is an error; a result is true / false |
| `str`, `cstr` | str | const char * | in: the tern string, NUL-terminated, valid only during the call (C must not keep it; the collector never runs during a C call). Out: copied into a tern string; NULL is an error |
| `ptr` | ptr | void * | opaque handle: only passed back to C. `ptr_null()`, `ptr_is_null(p)` (logic) and `ptr_str(p)` (copy a C string; error on NULL) are the only operations; it cannot be printed or compared |

Declarations are top-level only, may shadow builtins (`extern fn abs(x: int32) -> int32`), and take at most 8 arguments (registers only). Extern functions can be called but not used as values. Not supported: varargs functions (`printf`: Apple passes variadic arguments on the stack, so declaring one is undefined behaviour), structs by value, callbacks, writable buffers. Nothing is checked against the C prototype: a wrong declaration is undefined behaviour in both implementations. A missing library or symbol is an error at the declaration in both implementations, whether or not the function is called: `ffi.resolve` (dlopen of the named library / framework, libSystem when none is named, then dlsym) runs when the interpreter binds every `extern` before the program runs and when the compiler's checker declares it (so `tern.check` reports it too); a link failure on an extern's symbol is still mapped to the same error (`compiler.link_error`).

## Tasks and channels

Lightweight tasks that share nothing mutable and talk through typed channels. `examples/concurrency.tern` is a quorum vote in which some voters never answer.

```
fn partial(lo, hi, out) { ... send(out, s) }
let results = chan()                       # chan[int], inferred from the send
let t = spawn partial(1, 1000, results)    # task[unit]
let s = recv(results)                      # blocks until a message arrives
let r = recv_timeout(results, 200)         # opt[int]
let n = match r.ok { true => r.value, unknown => 0, false => -1 }
join(t)                                    # the task function's return value
```

| | |
|---|---|
| `spawn f(args)` | runs `f(args)` as a new task; the value is a `task[T]` handle (`T`: `f`'s return type). `f` must be a function named by a `fn` statement (top-level or nested); arguments are evaluated (callee first) by the spawner |
| `join(t)` | waits for the task, returns its result; joining again returns it again |
| `chan()` | a new unbounded FIFO channel `chan[T]`; `T` comes from inference like a list's element type |
| `send(c, v)` | appends; never blocks. An error on a closed channel |
| `recv(c)` | waits for the next message. An error on a closed, drained channel |
| `try_recv(c)`, `recv_timeout(c, ms)` | an `opt[T]` result `r`, see below; `try_recv` never waits, `recv_timeout` waits up to `ms` milliseconds |
| `close(c)` | no more sends (closing twice is an error); queued messages can still be received |

Messages from one sender arrive in the order sent; messages from different senders interleave in any order.

**"No message yet" is `unknown`.** `r.ok` is a logic value: `true` (a message, in `r.value`), `unknown` (nothing arrived yet: it may still come) or `false` (the channel is closed and drained: nothing will ever come). The compiler makes the program handle the unknown case: `r.ok` may only be the subject of a `match` (which must cover `true`, `unknown` and `false`, or use `_`), so `if r.ok { ... }` and `let ok = r.ok` are compile errors; and `r.value` is only available inside the `true` arm of `match r.ok`, for a variable `r` that the arm does not reassign. The interpreter has no static types, so there these are run-time errors (`if` on unknown, `.value` without a value).

**Tasks share nothing mutable** (checked by the compiler). Values cross a task boundary only as spawn arguments, messages and join results, and mutable values among them are copied (deeply), so no two tasks ever hold the same mutable object: lists, int / float vectors (`ints`, `floats`: element assignment), maps and sets (keys are immutable; values are copied), and records, sum values, tuples, `Option` / `Result` values that hold them through their **declared field types** at any depth (a `type Tree = Leaf | Node(Tree, list[int], Tree)` is copied node by node). Everything else is immutable (ints, trits, logic, floats, strings, numbers, tvecs (values: element assignment copies on write), records / sum values / tuples of immutable things), or is a channel or task handle (thread-safe, shared as is, whatever it carries). The interpreter copies by run-time value (`copy_value` in `tern/tasks.py`); compiled code copies by static type: for each concrete type (after monomorphization) that holds something mutable, the compiler emits a static *copy descriptor* (list → element descriptor; map → value descriptor; record / tuple → one descriptor per slot; sum type → one per constructor field; descriptors of recursive types point at each other) that `copy()` in `tern/rt_conc.c` follows. Copies don't preserve sharing: a record holding the same list twice arrives holding two lists. The compiler rejects:
- a spawned function that, directly or through the named functions it calls, captures or reads a variable that is assigned anywhere (`n = n + 1`) or re-bound, or that holds a list, a map or set, an int / float vector or a function value, also inside a record, sum value or tuple (pass it as an argument: it is copied; or send it);
- function values in spawn arguments, messages or task results, at any depth inside records, sum values, tuples and Options (closures could carry shared boxes), and recv results in messages;
- spawning a function value (`let h = mk(); spawn h()`): the callee must be a named `fn`, so its captures can be checked.

In generic code these checks are repeated for every instance during code generation (`fn snd(c, x) { send(c, x) }` is fine until some caller passes a function; a nested function spawned inside a generic function may not capture its list-typed parameter), so `tern.check` runs code generation too.

Captured variables that are never assigned and hold scalars, strings, channels or task handles are fine, as are nested functions (checked transitively). So data races on tern variables cannot happen; the only shared mutable state is inside channels and tasks, behind their locks.

**Deterministic interpretation.** The interpreter runs every task as a green thread (a Python thread holding a baton: exactly one runs at a time, see `tern/tasks.py`). By default the schedule is fixed (FIFO, switching only when a task blocks), so runs are reproducible. `Interpreter(seed=n)` picks a random task at every switch and preempts at random at loop iterations, calls and channel operations; `tern.tasks.run_schedules(src, seeds)` runs a program under many seeds and returns `{output: seeds}`, so a test can assert that its output does not depend on the schedule (`tests/test_concurrency.py` does this for every program). Time is virtual: `recv_timeout` only times out when no task can run any more (the clock then jumps to the earliest deadline), so "this worker never answers" is deterministic. When every task is blocked with no timeout pending, the interpreter stops with "deadlock: every task is blocked"; tasks still blocked when the main program ends are abandoned. A runtime error in any task ends the program with that error.

**Compiled** (`tern/rt_conc.c`): one detached pthread (16 MB stack) per task; a task object holds the closure, the arguments, a mutex + condition variable and the result. A channel is a mutex + condition variable and a linked list of heap nodes. `recv_timeout` is `pthread_cond_timedwait` (real milliseconds, so a slow worker can miss a short timeout; tests use generous ones). `print` takes a process-wide lock after evaluating its arguments, so one `print` is one whole line. Returning from the main program exits the process, whatever tasks are still running or blocked. Deadlocks are not detected: the program hangs (the tests run it under an alarm).

**GC with threads** (`tern/rt_gc.c`): stop-the-world at safepoints. Each thread has a record (stack top, a spilled-register buffer, and its task object as a root while it starts and runs). Once a second thread exists, small allocations come from per-thread caches and everything else takes a global heap lock (single-threaded programs never lock; see "Per-thread allocation caches" in the Memory section). A thread is *safe* (scannable, promising not to touch heap pointers) while it waits: for the heap lock, on a channel, for a join or for the print lock; it spills its callee-saved registers with `setjmp` into its record and publishes its stack pointer first. A collecting thread holds the heap lock, raises `rt_gc_stop`, waits until every other thread is safe, and scans each one's stack from its published stack pointer to its top plus its registers; a thread leaves the safe state only by taking the heap lock, i.e. after the collection. Compiled `while` / `for` loops in programs that spawn poll `rt_gc_stop` at the back-edge (three instructions; elided or batched where provably unneeded, see "Compiler optimizations"), so a long non-allocating loop in one task does not stall a collection in another. Runtime locks are never held while waiting for a collection. Runtime C threads that never allocate (e.g. data-parallel workers) need nothing; a C thread that is not a task but calls `rt_alloc` is adopted as a mutator for good, and must then wrap every blocking wait in `rt_gc_enter_safe()` / `rt_gc_leave_safe()`, or a collection would wait for it forever. `TERN_GC_STRESS=1` (a collection at every allocation, stopping every thread) is exercised with dozens of allocating threads.

Not yet: deadlock detection in compiled code; a thread per task (no pool), so blocked tasks cost a thread each (fine for thousands); `select` over several channels; bounded channels; the model builtins (`matvec` scratch, the RoPE cache in `rt.c`) are not thread-safe, so tasks should not call them concurrently; a long recursion without loops or allocation does not reach a safepoint; opaque runtime values (model records, FFI `ptr`) cross task boundaries uncopied and unchecked; copying a very long recursive value (a linked list of 100k+ nodes) recurses in C and in Python.

## Not yet

2-D parallel loops (`parallel for i in 0..n, j in 0..m`; nest a reduction instead), float reductions, calling closures / function values from parallel bodies. Strings indexed by code point; `try_` variants of `substr`, `chr` / `ord`, the writers and `rand_int`. Static types in the interpreter, the (1,1) "conflict" state (as a fourth, Belnap "both" logic value or in trit vectors), an order on logic (`<` / `<=>` on logic are errors), and tvec ordering. In compiled code, function parameters are monomorphic (a function passed as an argument has one type there, so `fn f(g) { g(1); g("s") }` is rejected), a nested function referenced by a non-`fn` statement before its definition group is complete (e.g. `fn a() { return b(1) }; print(b("s")); fn b(x) { ... }`) or re-bound / assigned in its block is monomorphic.

## Compiled functions are generic

The compiler infers types with let-polymorphism: `fn id(x) { return x }` can be used at int, trit, logic and str in one program, `fn twice(f, x) { return f(f(x)) }` with any `f`, `map` / `filter` / `fold` helpers over lists of any element type, nested or top-level, captured variables included. Each distinct instance gets its own specialized machine code (monomorphization), so `print` and the operators still lower to the type-specific instructions. Type errors are still compile errors, reported at the generic function's operation (`fn show(x) { print(x) }; show(f)` for a function f: print is not defined on fn(int) -> int).

Nested functions in one block may call each other in any order (mutual recursion such as `is_even` / `is_odd`), and stay generic: a block's nested functions form definition groups (strongly connected components of their call graph, as at top level), so a helper defined after its caller can be used there at int and str. The call graph follows names as the program binds them: a parameter, `let`, loop or pattern variable or nested `fn` that shares a function's name is not a call of it (so a local `out` in the prelude's `concat` and a user `fn out()` do not form a cycle that would make `concat` monomorphic; tests/test_call_groups.py). As in the interpreter, a function is bound when its `fn` statement runs: calling a sibling before that is the runtime error "undefined name".

## The compiler written in tern (`tern/tc`)

`tern/tc/*.tern` is a second implementation of this compiler, in tern (track 3 of `docs/selfhost.md`):
`ast.tern` reads the linked AST dump (`python -m tern.astdump prog.tern --linked`) into a flat node
store, `types.tern` / `check.tern` transcribe `Checker` (and `par.tern` tern/parallel.py's body rules),
`ranges.tern` tern/ranges.py, and `gen.tern` `CodeGen` / `DataGen`. It follows compiler.py's order of
work exactly, so its output is byte-identical to `python -m tern.compiler -S` (labels, instance
numbers, register choices, debug line table), and its errors are compiler.py's messages at the same
positions; `tests/test_tc.py` checks a corpus of programs and errors (`tests/tc_corpus`). Constructs
it does not cover (tensors, GPU code, extern) end with `UNSUPPORTED`. A change to compiler.py's
output needs the same change in `tern/tc/gen.tern` (or check.tern), or test_tc fails.

    uv run python -m tern.astdump prog.tern --linked > prog.ast
    uv run python -m tern tern/tc/main.tern prog.ast "$(realpath prog.tern)" "$PWD" . > prog.s

## Build caches

`build` (`tern/compiler.py`) compiles with ternc by default on macOS arm64 (docs/ternc.md, "The default
compiler"): one ternc per source key in the main checkout's `build/ternc-cache/`, which links in-process and needs
neither cache below (its runtime objects are inside its `libtern_rt.a`). With compiler.py (`TERN_COMPILER=python`,
Linux, `-g`), it reuses two on-disk caches, both safe under parallel builds (written to a temporary name, renamed
into place):

- **Runtime objects** (`TERN_RUNTIME_CACHE`, default `$TMPDIR/tern-runtime-cache`): each `rt_*`
  runtime compiled once, keyed by a hash of its source, the local files it `#include`s /
  `#embed`s (found by scanning the source, recursively, plus `RUNTIME_DEPS`), the flags and the
  clang version.
- **Linked executables** (`TERN_BINARY_CACHE`, default `$TMPDIR/tern-binary-cache`;
  `TERN_NO_BINARY_CACHE=1` turns it off; `-g` builds bypass it): keyed by everything the link
  reads: the generated assembly, the runtime objects' names (which carry their hashes), the clang
  version, CFLAGS / frameworks, the extern libraries (with the contents of any given as a file)
  and the SDK / library-path environment. Keying on the assembly rather than the compiler's
  source makes it impossible to serve a binary from an older compiler: any codegen change that
  alters a program's output gets a new entry, and one that doesn't reuses the old. A hit skips the
  clang link (most of a build); codegen still runs. Entries unused for 3 days are dropped, and
  the least recently used ones beyond 2 GB (checked at most every 10 minutes). The test suite
  builds the same programs again in the GC-stress pass of `scripts/check.py`, and across runs.

The interpreter likewise parses and checks the prelude once per process: every `Interpreter()`
runs the same prelude into a fresh type environment, so later ones reuse that AST and only
register its types (this was ~20 ms per `Interpreter()`, most of many small tests).

## Compiler optimizations

All semantic: compiled output stays identical to the interpreter's (the differential tests,
`tests/test_ranges.py`, `tests/test_safepoints.py`, `tern.fuzz`).

- **Range analysis** (`tern/ranges.py`, run per function instance by `CodeGen.function`): an
  interval abstract interpretation of the body proves int `+ - *` (and `<< c`) results that stay
  within ±INT_MAX; those compile to a plain `add` / `sub` / `mul` instead of the checked fast
  path (overflow flag + `cmp`/`ccmn` against x28 = INT_MAX, wrapping slow path), and a function
  with no checks left doesn't load x28. Tracked: the function's own non-captured locals (a name
  used in a nested function, a global, or one assigned in a `parallel` body is always "any int").
  Sources of bounds: int literals, arithmetic on bounded operands, `for i in lo..hi`
  (i in [min lo, max hi - 1]), branch conditions (`i < n` bounds i by max(n) - 1 in the true
  branch, `&` / `|` / logic `-` followed; conditions with assignments are not used), `len` and
  the std length primitives (0..2^56), string bytes (0..255), `prim.hash` (0..2^62),
  `prim.bit_and` with a non-negative side, `abs` / `min` / `max`, `/ % >>` and tritwise `& |`
  (bounded by their operands). Loops are iterated to a fixpoint, widening bounds that still move
  after two rounds to ±INT_MAX; `break` / `continue` / `return` states are followed. So
  `while i < n { ... i = i + 1 }` (any n), `for` counters, `2 * i + 1` of a `for` index, masked
  probe steps `prim.bit_and(s + 1, mask)` lose their checks; a counter compared with `!=`, a
  product of parameters, or an accumulator (`total = total + x`) keep them. Not done:
  interprocedural ranges (arithmetic on parameters stays checked).
- **List index bounds checks** (`tern/ranges.py` `inbounds_indexes`, `tern/tc/ranges.tern`;
  `tests/test_inbounds.py`): `xs[i]` and `xs[i] = v` on a list or `ints` compile to the load / store
  alone (no `ldr` of the length, `cmp`, `b.hs` to the error path) inside `for i in lo..len(xs)`
  when lo is an int literal >= 0, the body never binds or assigns `xs` or `i`, holds only plain
  statements and expressions (no nested `fn`, `spawn`, `parallel`), and calls only builtins that
  neither change a list's length nor run program code (`len print str float int abs min max sqrt`):
  then nothing (not `xs`, an alias, a callee or a closure) can shrink the list, and
  0 <= lo <= i < len(xs) at loop start holds for every access. Programs that use tasks keep every
  check (another task could shrink a shared list). Everything else keeps its check: `for x in xs`,
  an index other than the loop variable (`xs[i - 1]`), a body that pushes / pops anything or calls a
  function. Not done: other bounds (`lo..n` with a known `n <= len(xs)`, `while` loops), loading the
  items pointer once per loop instead of per access. Measured with
  `scripts/research_bounds/bench.py` (collatz, fib(35), list sum vs `clang -O2` / `-O2 -ftrapv`).
- **GC safepoint polls** (programs that spawn tasks only; `CodeGen.safepoint`): a loop back-edge
  polls `rt_gc_stop` (adrp / ldr / cbnz) except (1) when every iteration allocates a list or
  tuple before any branch (allocation is a safepoint: `rt_alloc` takes the locked slow path while
  `rt_gc_stop` is set), or (2) an innermost `for` over at most 1024 ints (range analysis) whose
  body has no loop and calls only O(1) builtins (`CodeGen.straight_body`). Other `for` loops with
  such a body poll every 1024 iterations (a `tst` of the counter's low bits; the load is out of
  line). `while` loops and loops calling tern functions poll every iteration. Measured (best of
  7, loaded machine): a 64-trip inner loop 150 -> 137 ms, other loops unchanged within noise.
  `sleep_ms` in a multi-threaded program is now a safe state (it no longer holds up a
  collection for the sleep's length). A long non-allocating loop in one task still lets another
  task collect: `tests/test_safepoints.py` checks that collections are not delayed by spinners.
- **Smaller wins**: `for x in list` indexes inline (bounds-checked: the list may shrink);
  a `for i in lo..hi` variable is copied straight from the counter register; `while true` has
  no test; `prim.key_eq` of words / strings in a condition is a compare and branch; `prim.byte`
  / `prim.bit_and` read their operands' registers directly; constants that are mostly ones
  (negative) load with `movn`; and a peephole pass (`peephole`) folds `mov x0, xN; ldr x0, [x0..]`,
  drops `mov x0, xA` right after `mov xA, x0`, and dead `mov x0, #0` / `movz x0` before an
  instruction that overwrites x0.
- **Effect** (best of 7 alternating runs, load average 30-50; before = the std-library merge):
  maps, 100k ops, ns/op, int insert / lookup / remove 22 / 12 / 10 -> 22 / 10 / 10, str
  29 / 19 / 18 -> 28 / 19 / 18, tuple 28 / 18 / 17 -> 28 / 17 / 16; strings on 1.6 MB, split
  4.98 -> 4.19 ms, join 4.67 -> 4.66, replace 2.81 -> 2.75, find 0.90 -> 0.91; Collatz 0.078 ->
  0.077 s (its hot `3 * n + 1` and step counter are not provable); a for-each sum over a list
  205 -> 114 ms (inline indexing). The map lookups are dominated by cache misses on the index /
  hashes / keys lists (`sample`: `_find`), not by the checks the analysis removes (since
  addressed by the map's layout: "Maps and sets").

## User-defined types: records, sum types, tuples, pattern matching

```
type Point = { x: int, y: int }                      # record; field types are annotated
type Pair[a, b] = { fst: a, snd: b }                 # generic record
type Shape = Circle(float) | Rect(float, float) | Empty
type Tree[a] = Leaf | Node(Tree[a], a, Tree[a])      # generic, recursive sum type
type Op =                                            # multi-line: a leading | is allowed
    | Plus
    | Lit(int)

let p = Point { x: 1, y: 2 }
let q = Point { y: 5, ..p }                          # functional update: a copy with y replaced
print(p.x, q, Circle(1.0), Empty, (1, "a").1)        # 1 Point { x: 1, y: 5 } Circle(1.0) Empty a
let (d, m) = (17 / 5, 17 % 5)                         # tuples; let takes any irrefutable pattern
let Point { x, .. } = p
fn area(s) {
    return match s {
        Circle(r) if r > 0.0 => 3.0 * r * r,         # guard: a logic condition, as for `if`
        Rect(w, h) => w * h,
        _ => 0.0
    }
}
```

- `type` is a top-level declaration (a contextual word: `type` is still usable as a name). Type and constructor names start with an uppercase letter; type parameters are lowercase. Annotation types: `int float str trit logic tvec ints trits floats tfloat rational decimal`, `list[T]`, `(T, U)`, `fn(T, U) -> R`, declared types `Name[T, ...]`, and the declaration's parameters. Declarations may refer to each other in any order. Constructor names are global (unique across types) and cannot be re-bound as variables.
- Records are immutable: no field assignment; `T { f: v, ..base }` builds an updated copy (`base` is evaluated first, then the fields in source order). A record literal must give every field (or `..base`), each once. `Name {` starts a record literal only when followed by `field:` or `..`, so `if Flag { x }` is still an `if`.
- Constructors with fields are functions (`map(xs, Some)`), constructors without fields are values (`None`). Tuples: `(a, b, ...)` (2 or more items), `t.0`, `t.1` (write `(t.0).1` for nested), and patterns.
- `match` patterns: literals (`'+'`, `true`, `3`, `-1`), `_`, a lowercase name (binds), constructors `Some(p)`, tuples `(p, q)`, records `P { x, y: p, .. }` (`x` alone binds field x; without `..` every field must be named), nested to any depth, and `pat if cond =>` guards. Arms are tried in order; bindings are scoped to the arm (closures may capture them).
- **Exhaustiveness** is checked statically, before the program runs or compiles, by the same code for both (`tern/datatypes.py`, Maranget's usefulness algorithm with a witness): `non-exhaustive match: missing Some(None)`. Guarded arms do not count toward coverage. Trit / logic columns need all three values or a catch-all; integer columns need a catch-all. `let` patterns must be irrefutable (`refutable pattern in let: missing None`). Other static errors: unknown constructors, wrong arity, unknown record fields, a name bound twice in one pattern, patterns of different types in one column (`match patterns mix Option and Result`). The literal-only matches of before keep their parser checks and their code. Because guards are excluded, a match can never fall through at run time; the compiled code still has an error path ("no match arm").
- A guard is a condition like `if`'s: it must be logic, and `unknown` is the run-time error "condition is unknown; use match to handle it" in both implementations.
- `==` / `!=` are structural on records, sum values and tuples of the same type, and allowed when every component type supports `==` (int, trit, logic, float, str, tvec, tfloat / rational / decimal, other user types and tuples): so not with list or fn fields (a compile error; a run-time error in the interpreter). `<`, `<=>` ... are not defined on them.
- `print` shows `Point { x: 1, y: 2 }`, `Some(Rect(1.0, 2.0))`, `None`, `(1, "s", '+')`: strings inside a value are quoted. Lists, maps and sets print the same way, nested anywhere (`["a"]`, `{"k": [1]}`, `{1, 2}`): compiled, a list goes through `rt_print_list` and a map / set through `rt_print_entries` (tern/rt.c, the live entries of the std `Map` record in insertion order), each item printed by its type's print helper. The compiler rejects printing values that contain functions or `()`.

**Prelude** (in `tern/datatypes.py`, available to every program; a user definition of the same name wins): `type Option[a] = Some(a) | None`, `type Result[a, e] = Ok(a) | Err(e)`, and `unwrap_or(o, d)`, `is_some`, `is_none`, `map_option(o, f)`, `and_then(o, f)`, `ok_or(o, e)`, `is_ok`, `is_err`, `result_or(r, d)`, `map_result(r, f)`, `map_err(r, f)`, `and_then_result(r, f)`, `ok(r)` (→ Option). A missing value is `None`; `unknown` stays the logic value.

**Types in the compiler.** Hindley-Milner as for the rest: `Option[a]` is a type constructor, constructors are instantiated afresh at each use, field access and `.0` wait until the operand's type is known, and generic functions over user types are monomorphized as usual. The interpreter is dynamically typed and does not check field annotations (a program that compiles behaves identically in both; `P { x: 1.5 }` for `x: int` is a compile error but runs in the interpreter).

**Type annotations** (`let x: T`, `fn f[a](x: a, n: int) -> R`; docs/LANGUAGE.md section 18). Parser: `Let.ann` / `LetPat.ann`, `Func.tparams` / `Func.anns` (None when no parameter is annotated) / `Func.ret_ann`, all type expressions (`P.TyName` / `TyTuple` / `TyFn`, the same nodes as `type` declarations use; `TyName("_")` is a placeholder, `TyName("geometry.Point")` a module-qualified type). Static validation for both implementations: `datatypes.check_annotations` (known names, arities, type parameters in scope, C types rejected). The checker turns an annotation into a type with one function, `Checker.conv(type expr, {param name: TVar})` (`Checker.annotation` uses the type parameters in scope), and unifies it with the inferred type: `annotated` (let), `argument` (calls of a named function with annotated parameters), `returned` / `no_return` (results), each re-raising a mismatch with both types named. Declared type parameters are *rigid* `TVar`s (`TVar.rigid` = the name) while their function's body is checked (`fn_type`, `tyvars`): `unify` binds flexible variables to them but refuses to bind them, so the body can't fix them; after the definition group is generalized, `release` makes them ordinary variables (and reports one the environment fixed: "type parameter a is not generic"). Instances are then the usual fresh copies, so codegen is unchanged. Inside a mutually recursive group calls stay monomorphic (as without annotations). The module resolver renames annotation type names like field annotations (not a type parameter of an enclosing function; `alias.Type` to the member's mangled name). The interpreter checks the outermost shape at `let`, call and return (`Interpreter.fits`). Extern declarations parse their types with the same `type_expr` (then `ffi.check_decl` restricts them to the FFI scalar names).

**Compiled representation.** Values are 8-byte slots. A record is an `rt_alloc` object with its fields in declaration order; a tuple likewise; a sum value is `{tag, fields...}` with tag = the constructor's index; a constructor without fields is a static `{tag}` object in the data section (outside the collector's heap, so ignored by it). A match evaluates the subject once, keeps it on the stack while each arm is tested (tag and literal compares along the pattern's path), binds the arm's variables like `let`s (heap boxes when captured), evaluates the guard, then runs the arm. `print` and `==` call helpers generated per ground type (`_tprintN`, `_teqN`); a constructor used as a function value is a static closure of a generated `_tk_Type_Ctor`.

**Modules.** Type and constructor names are module members like functions (`modules.DEFINITIONS`): mangled to `shapes.Circle` internally, printed as declared (`Circle(1)`). Import them with `from shapes import Shape, Circle`; `shapes.Circle(1)` works in expressions, but record literals and patterns need the imported (unqualified) names. Pattern variables are locals of their arm; a top-level `let` pattern defines module members. Prelude names are visible in every module.

**Standard library.** `get_env(name)` (prelude) is the `Option[str]` form of `env` / `has_env`; `try_parse_int`, `try_parse_float`, `try_read_file`, `try_read_lines`, `try_read_bytes` return a `Result` and `try_find`, `try_get` an `Option`. Their C versions (tern/rt_std.c) build the `{tag, field}` objects directly: the prelude's types cannot be redefined, so `Some` / `Ok` are tag 0 and `None` / `Err` tag 1 (`None` is a static `{1}`); the parsers and file readers share one implementation that reports failure as a message, which the failing builtin passes to `rt_error` and the `try_` one wraps in `Err`.

**`?`, unwrap, expect, panic.** `x?` checks x's tag and, for `Err` / `None`, branches to the function's epilogue with the same object in x0 (the representation does not depend on the `Ok` type, so no copy is made); else it loads the field. The checker waits until x's type is known (or takes the shape of the function's return type) and then unifies the return type with `Option[_]` / `Result[_, e]`. Placement (`?` outside a function or in a parallel body, a function with `?` but no `return`) is checked in tern/datatypes.py, so both implementations report it before running. `unwrap` / `expect` failures are out-of-line `rt_error` calls; `unwrap` on an `Err` builds its message with the type's print helper through `rt_show_via`, so the error type must be printable in compiled code.

Not yet: field assignment, or-patterns, string literal patterns, exhaustiveness-aware unreachable-arm warnings, traits / type classes (so no `==` or `print` overloading per type), and automatic error conversion in `?` (use `map_err(r, f)?`).

## Standard library written in tern

The direction: builtins written **once, in tern**, compiled by tern's own compiler and run by the
interpreter, instead of twice (C for the compiler, Python for the interpreter) kept identical by
hand. Only a thin layer stays low-level until tern has raw-memory features: the collector,
threads, syscalls, Metal, NEON kernels, and the primitives below.

- **Where.** `tern/std/<module>.tern`, loaded by `tern/std/__init__.py`. `tern/std/prelude.tern`
  is the public prelude library (names visible to programs, see above). The other modules
  implement builtins: `map.tern` (all `map_*` / `set_*` and `len` of a map) and `strings.tern`
  (`split`, `join`, `replace`, `trim`, `starts_with`, `ends_with`, `contains`, `find`,
  `try_find`). `std.BINDINGS` maps each builtin name to its std function.
- **Names.** A std module is linked like an imported module named `std.<module>`: its names
  become `std.<module>.<name>`, which programs can't spell, so a program defining its own `split`
  or `len` changes nothing in std code (and its own `split` shadows the builtin, as before). Std
  code calls only its own functions, the prelude's constructors, and primitives `prim.<name>`.
- **Compiler.** `std.with_std` adds the std types and the bound functions a program mentions (and
  what they reach) in front of the program; the checker checks each builtin call with the
  builtin's own rules (unchanged messages), then `Checker.bind_std` instantiates the std function
  for the call's types and `CodeGen.call` emits a call to that instance. Call sites inside std
  code are left out of the position table, so errors are reported at the user's call.
- **Interpreter.** A std module is parsed once per process and run in an interpreter the first
  time one of its builtins is called (`Interpreter.std_fn`). The builtin's Python wrapper
  (`maps.builtins`, `stdlib.string_builtins`) checks argument types (what the compiler checks
  statically) and calls the tern function; errors are re-raised at the call.
- **Primitives** (`prim.*`; Python in `std.interp_prims`, inline asm / C in `CodeGen.prim_call`,
  `tern/rt.c`, `tern/rt_std.c`): `hash(k)` (key hash in [0, 2^62)), `key_eq(a, b)`,
  `bit_and(a, b)`, `len(l)` / `push(l, x)` (lists; not redefinable), `list_truncate(l, n)`,
  `list_fill(l, n, x)` (append n copies), `reserve(l, n)` (room for n more elements; not used by
  the std code now: reserving the map's entry lists in `_rebuild` measured ~10% slower inserts than
  letting pushes double them, and split / replace don't know their piece counts up front),
  `int_zeros(l, n)` (a `list[int]` becomes n zeros in fresh pointer-free storage the collector
  never scans: the map index), `str_len(s)`, `byte(s, i)` (unchecked), `str_slice(s,
  a, b)` (unchecked bytes a..b), `str_concat(parts)` (one allocation), `fail(msg)` (panic).
  The unchecked ones are for std code only (programs can't name them).
- **Adding a std function**: write it in a `tern/std/*.tern` module (a new module needs no
  registration), bind the builtin name in `std.BINDINGS`, keep (or add) the builtin's checker
  signature in `compiler.py` (`STD_BUILTINS` or a `*_call` rule) and an argument-checking wrapper
  for the interpreter that calls `std(module, fn)`; delete the old C / Python bodies. A new
  primitive needs all three of `std.PRIMS`, `std.interp_prims` and `Checker.prim_call` /
  `CodeGen.prim_call`.
- **Codegen for it.** List indexing, element assignment and `push` are inline in compiled code
  now (bounds check + load / store, calling the runtime only to report an error or grow), which
  is what the tern hash map's inner loops need.
- **Speed, compiled** (tern vs the C it replaced): maps, 100k ops, ns/op, best of 7 alternating
  runs x 5 reps, load average 21-28, with the fingerprinted index (before it in brackets): int
  keys insert 21 (28) vs 15, lookup 12 (16) vs 10, remove 12 (12) vs 9; str keys 28 / 16 / 18
  (35 / 19 / 18) vs 26 / 15 / 13; (int, i % 7) tuple keys 37 / 32 / 21 (43 / 38 / 21) vs
  30 / 21 / 31. Tried and dropped (no gain or slower): index load up to 2/3 or 3/4 instead of 1/2
  (more probes; growing x2 instead of x4 also doubled rebuild time), triangular instead of linear
  probing, pre-sizing the entry lists, a pointer-free hashes list. Strings, 2 MB:
  join 3.6 vs 1.2 ms (it builds a 400k-element list for `prim.str_concat`), split 4.2 vs 2.9,
  replace 5.6 vs 3.1, find / contains 2.3 / 1.1 vs 1.1 / 0.5 (a byte loop vs libc `strstr`).
- **Speed, interpreted**: tree-walking the tern code is much slower than the Python dict / str
  methods it replaces (maps ~10x, string functions ~15x), so the interpreter swaps the two hot
  helpers `std.map._find`, `std.map._put` (insert, with its `_rebuild`) and
  `std.strings._find_from` for Python transcriptions
  (`std.interp_fast`, the same results by construction, as for the prelude's sort;
  `Interpreter.STD_FAST = False` turns them off, and `tests/test_std.py` compares both, outputs
  and the map record's internal state).
- **Parts of the implementation** written in tern (docs/selfhost.md) are ordinary importable modules
  run by the interpreter from Python: the theorem prover `tern/std/prove.tern` (tern/prove.py hands it
  the theorems at parse time) and the compiler's rule pass `tern/std/rulepass.tern` (on `sym`;
  tern/rules.py hands it the int expressions). `tern/inproc.py` runs them in one interpreter per
  process, created on first use, with the programs as data in the AST interchange format
  (tern/astdump.py, `tern/std/sexpr.tern`). They have no Python transcriptions: being slow in the
  interpreter is the price of one implementation until the compiler runs them.

## The lexer and parser in tern

`tern/std/tlex.tern` and `tern/std/tparse.tern` are `tern/lexer.py` + `tern/parser.py` written in tern
(docs/selfhost.md, track 2): `tparse.parse(src, file)` gives the program as the `SX` tree of the AST interchange
format (`tern/astdump.py`, `tern/std/sexpr.tern`), byte for byte the same dump (`tparse.dump_program`), or the same
`(message, line, col)` error, including the parse-time lowerings (invariant / decreases / theorem, auto loops, learn
blocks); `equations { }` is not ported. `scripts/tparse_corpus.py` checks it against the Python parser on every tern
file in the repository; `examples/tparse_dump.tern` is the command.

## Maps and sets

```
let m = map_of([("a", 1), ("b", 2)])     # map[str, int]; map_new() for an empty one
map_set(m, "c", 3)                        # insert / replace (in place: maps are references)
print(map_get(m, "a"), map_get_or(m, "z", 0), map_has(m, "b"), len(m))   # Some(1) 0 true 3
map_remove(m, "b")                        # true if it was there
let ks = map_keys(m)                      # [a, c]: insertion order; also map_values, map_items
let s = set_of([3, 1, 3])                 # set[int]; set_new, set_add, set_has, set_remove, set_items
```

Full reference with tested examples: docs/LANGUAGE.md section 19. Decisions:

- **Builtins, no literal syntax.** `{` already starts blocks, match-arm blocks and record literals
  (`Name { f: v }`), so a `{k: v}` literal would make `x => {` ambiguous; `map_of([(k, v), ...])`
  and `set_of([...])` reuse list and tuple literals instead. No `m[k]` either: `map_get` returns
  the prelude `Option`, `map_get_or` takes a default. Names are prefixed (`map_*`, `set_*`, like
  `tvec_*`) so they don't collide with the string `contains` / `find`; user functions of the same
  names shadow them, as for other builtins.
- **Reference semantics**, like lists: a map is mutable and shared by assignment and calls.
- **Insertion order** for `map_keys` / `map_values` / `map_items` / `set_items` (Python dict
  semantics: replacing keeps the position, remove + add moves to the end). **One implementation,
  written in tern** (`tern/std/map.tern`, see "Standard library written in tern"), run by the
  interpreter and compiled by the compiler: CPython-dict-like, dense entry lists (keys, values,
  hashes) in insertion order plus an open-addressing index (linear probing, tombstones, compacted
  and rebuilt at 2x the live entries when the entry lists reach their capacity). Iteration walks
  the entries, so the order never depends on hashes. An index word is the entry number + 1 (low
  32 bits) plus bits 32..61 of the key's hash as a fingerprint, so a probe skips non-matching
  slots without reading the hashes or keys lists: a hit reads the index, `keys[i]` and `vals[i]`
  (was: index, `hashes[i]`, `keys[i]`, `vals[i]`), and a miss or an insert usually only the index.
  The index is made by `prim.int_zeros` (pointer-free, so the collector doesn't scan it, and no
  separate zero fill). `map_set` / `set_add` probe once and insert at the first free slot they
  passed (`_put`). `tern/maps.py` only wraps it for the
  interpreter (`TMap`: argument checks, `print`, `len`, task copies).
- **Hashable keys**: int, trit, logic, str, and tuples / records / sum values of hashable
  components (checked statically by `Checker.check_hashable`, at run time by `maps.canon`).
  Floats are rejected (rounding and nan make float keys a trap), as are tfloat / rational /
  decimal (their equality is by value across representations; not worth a canonical hash yet),
  lists, maps, sets, functions and vectors. Equality is the structural `==`.
- **Compiled code**: `map[k, v]` / `set[k]` stay opaque types for the checker (its error
  messages are unchanged); a value is a pointer to the std record `Map[k, v]` (`Map[k, int]` for
  a set), and each `map_*` call is a call to the std function's instance for the key / value types
  (monomorphized). Hashing is `prim.hash`, specialized per key type: an inline splitmix64 for int /
  trit / logic, `rt_hash_str` (FNV-1a) for str, and for user types and tuples the generated
  helpers `_thashN` (the tag, then each field's hash, combined with `rt_hash_mix`); equality is
  `prim.key_eq` (the structural `_teqN`). Fixed constants, so runs are deterministic. The
  interpreter hashes with Python's `hash` of the canonical key (never observable: order doesn't
  depend on hashes).
- **Tasks**: a spawned task may not capture a map or set (`would share the map 'm'`, as for
  lists); a map / set crosses a task boundary as a copy, wherever it sits (in a list, tuple,
  record...): its copy descriptor is the std record's, `{2, 5, ...}` with a list descriptor per
  field (`CodeGen.desc_label` maps `map` / `set` to `Map`), so the existing list / record copy
  machinery of `tern/rt_conc.c` copies it, values with their type's descriptor.
- Maps can't be used in `parallel` bodies (the map builtins are not pure).

Not yet: `for k in m` (once plain `for` loops exist), a literal syntax, `m[k]` sugar, `==` / print
of maps in compiled code, number keys, sorted maps.
