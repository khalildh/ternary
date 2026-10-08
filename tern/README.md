# tern: tree-walking interpreter

A first, dynamically checked implementation of the core features from point 3 of the brief. It fixes the semantics that the ARM64 compiler will later have to reproduce.

```sh
uv run python -m tern examples/demo.tern   # run a file
uv run python -m tern                      # REPL
uv run pytest tests                        # tests
```

## Values

| type | literals | notes |
|---|---|---|
| `int` | `42`, `0t+-0+` (= 19) | 40-trit balanced integer, range ±6,078,832,729,528,464,400 |
| trit | `'-'`, `'0'`, `'+'` | a balanced digit: a number (`sign(x)`, `v[i]`) or an ordering (`a <=> b`) |
| logic | `true`, `unknown`, `false` | Kleene truth value: comparisons return it, `if` / `while` take it. Printed as `true` / `unknown` / `false` |
| float | `1.5` | hardware f64; mixing with int in an operator is an error, so use `float(n)` / `int(x)` (rounds to nearest) |
| list | `[1, 2]`, `a[i]`, `push(a, v)`, `len(a)` | |
| str | `"..."` | only for `print` and file paths |
| chan, task | `chan()`, `spawn f(x)` | a typed channel `chan[T]` and a task handle `task[T]`; see "Tasks and channels" |

### logic vs trit

The digit `'0'` used to mean "unknown" in logic, "equal" from `<=>`, "zero" from `sign()` and a skipped weight, so `if a <=> b { ... }` failed exactly when `a` equalled `b`. Truth values are therefore their own type, `logic`: comparisons return `true` / `false`, `if` / `while` accept only logic, and `<=>` keeps returning a trit (an ordering, to `match` on). Both use the same -1 / 0 / +1 encoding (false / unknown / true), so `&` `|` `-` are the same min / max / negate on both, and compiled code is identical: the split is type-level only. Mixing them in one operator is an error (like int / float); convert with `logic(t)` (`'+'` → true, `'0'` → unknown, `'-'` → false) and `trit(l)`. Belnap's fourth value ("both") is out of scope, but the unused (1,1) state of the (p, n) encoding could carry it later.

## Operators

| op | on logic | on trits | on ints |
|---|---|---|---|
| `a & b`, `a \| b` | Kleene AND / OR (min / max, false < unknown < true) | min / max | applied to each of the 40 trits |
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

Builtins: `print`, `tern(x)` (to `0t` text), `sign(x)` (int → trit), `int(t)` (trit → -1/0/1, float → nearest int; not defined on logic), `logic(t)` (trit → logic), `trit(l)` (logic → trit), `float(n)`, `len`, `push`, `abs`, `min`, `max`, `INT_MAX`.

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

## Packed trits and BitLinear

`load_trits(path)` reads a 2-D `.npy` of −1/0/+1 into a trit matrix stored in the (p, n) bit-pair encoding. `load_ints` / `save_ints` read and write int vectors. `matvec(W, x)` multiplies them without multiplies: AND + popcount over the 8 bit-planes of int8 activations (see `tensors.py`).

`uv run python -m phase0.check_tern` runs `examples/bitlinear.tern` on layer 0's q_proj from the trained `ternary-bitnet` run and checks that the integer outputs match MLX exactly.

## Running the whole model

`examples/forward.tern` greedily generates 20 tokens from the trained `ternary-bitnet` model, one token at a time with a KV cache. The layer structure is written out in the language (norm → q/k/v → RoPE → attention → subln → o_proj → residual → norm → gate/up → SiLU · up → subln → down → residual); numpy-backed builtins do the vector work:

`load_model` (records with `.field` access), `row`, `rmsnorm`, `quantize` (→ `{ints, scale}`), `matvec` + `rescale` (the BitLinear), `fmatvec` (tied output head), `rope`, `attend`, `silu`, `argmax`, `save_floats`. Float vectors support elementwise `+ - * /`, with each other or with a float.

`uv run python -m phase0.check_forward` exports the checkpoint to `data/check/forward/`, runs the program, and compares against MLX in float32: generated tokens position by position, and logits per step.

## Storage: 5 trits per byte (`.t5`)

Trit tensors on disk use the brief's storage encoding (`tern/storage.py`): five trits per byte, 3^5 = 243 of 256 states, 1.6 bits per trit. Trits are flattened row-major and grouped by five; a group is a little-endian base-3 number with digit = trit + 1, so `byte = Σ (tᵢ+1)·3ⁱ` (first trit least significant; `byte − 121` is the balanced value). The tail is padded with 0-trits; bytes 243–255 are invalid.

A `.t5` file is a container of named tensors: magic `TRT5`, u16 version (1), u16 reserved, u32 count, then per entry: u16 name length + utf-8 name, u8 ndim, u8 flags (bit 0: has scale), ndim × u64 shape, optional f32 per-tensor scale, u64 payload length, packed bytes. All little-endian. A single-tensor file has one entry named `""`.

`load_trits(path)` accepts `.t5` (by extension or magic) as well as `.npy`; for a multi-tensor file name the entry as `"model.t5#layers.0.attn.q_proj"`. `save_trits(path, W)` / `save_trits(path, W, scale)` writes a single-tensor `.t5`.

`uv run python -m phase0.export_t5` writes all 84 BitLinear layers of `ternary-bitnet` (codes and scales from `ternary_codes`, checked exactly on read-back) to `build/ternary-bitnet.t5`: 16.2 MiB, versus 324 MiB for the same weights in fp32 (20×) and 348 MiB for the whole fp32 safetensors.

## Packed trit vectors: `tvec`

A fixed-length vector of trits in the (p, n) bit-pair encoding of brief point 2 (+ = (1,0), 0 = (0,0), − = (0,1); (1,1) is never produced). Interpreted (`tern/tvec.py`, planes are Python-int bitsets) and compiled (`tern/rt_tvec.c`, NEON over 128 trits per instruction). Values are immutable.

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
| `tvec_all(v)`, `tvec_any(v)` | Kleene AND / OR over the whole vector as logic (they are truth reductions; `true` / `false` for an empty vector). Elements stay trits: `v[i]`, `tvec_get`, `tvec_list`, `tvec_count(v, t)` and `tvec([...])` use trits |

Shown as `<tvec LEN:digits>` with index 0 first, e.g. `tvec_of(19)` is `<tvec 40:+0-+000...0>`; more than 64 trits print the first 64 followed by `...`.

## Memory: garbage collection (compiled)

Compiled programs free memory automatically with a conservative mark-and-sweep collector (`tern/rt_gc.c`, linked by `build()`). Roots are the native stack (callee-saved registers spilled with `setjmp`) and the program's global slots, which the compiler brackets with `_tern_globals_start` / `_tern_globals_end` and registers via `rt_gc_init` at the top of `_main`. Any word that points into a live object (interior pointers included) keeps it alive. The heap is a reserved address range of 16 KB pages: small objects in size-classed pages, big ones in page runs; a collection runs when the heap in use reaches max(8 MB, 2 × live after the last collection), and swept pages are reused rather than returned to the OS.

Runtime code (rt.c, rt_tvec.c, and new runtimes such as number types) allocates language-visible objects with:

| call | memory |
|---|---|
| `void *rt_alloc(size_t n)` | zeroed; its words are scanned for pointers (lists, records, closures, boxes, headers that point elsewhere) |
| `void *rt_alloc_atomic(size_t n)` | not zeroed, never scanned: pointer-free payloads (float / int data, trit planes, strings); pointers into the object itself are fine |
| `void *rt_alloc_atomic_zeroed(size_t n)` | zeroed, never scanned |

Memory from `malloc` is not scanned: a malloc'd block must never be the only reference to a collected object. Pointer-free runtime caches (matvec scratch, RoPE tables) and model weights (`load_model`'s trit tables and embedding, loaded once) stay malloc'd. `TERN_GC_STRESS=1` collects on every allocation (for testing); `TERN_GC_STATS=1` prints collection counts and the heap high-water mark at exit. The interpreter relies on Python's memory management.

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

**Tasks share nothing mutable** (checked by the compiler). Values cross a task boundary only as spawn arguments, messages and join results, and lists among them are copied (deeply), so no two tasks ever hold the same list; everything else is immutable (ints, trits, logic, floats, strings, tvecs, numbers), or is a channel or task handle (thread-safe). The compiler rejects:
- a spawned function that, directly or through the named functions it calls, captures or reads a variable that is assigned anywhere (`n = n + 1`) or re-bound, or that holds a list or a function value (pass it as an argument: it is copied; or send it);
- function values in spawn arguments, messages or task results (closures could carry shared boxes), and recv results in messages;
- spawning a function value (`let h = mk(); spawn h()`): the callee must be a named `fn`, so its captures can be checked.

Captured variables that are never assigned and hold scalars, strings, channels or task handles are fine, as are nested functions (checked transitively). So data races on tern variables cannot happen; the only shared mutable state is inside channels and tasks, behind their locks.

**Deterministic interpretation.** The interpreter runs every task as a green thread (a Python thread holding a baton: exactly one runs at a time, see `tern/tasks.py`). By default the schedule is fixed (FIFO, switching only when a task blocks), so runs are reproducible. `Interpreter(seed=n)` picks a random task at every switch and preempts at random at loop iterations, calls and channel operations; `tern.tasks.run_schedules(src, seeds)` runs a program under many seeds and returns `{output: seeds}`, so a test can assert that its output does not depend on the schedule (`tests/test_concurrency.py` does this for every program). Time is virtual: `recv_timeout` only times out when no task can run any more (the clock then jumps to the earliest deadline), so "this worker never answers" is deterministic. When every task is blocked with no timeout pending, the interpreter stops with "deadlock: every task is blocked"; tasks still blocked when the main program ends are abandoned. A runtime error in any task ends the program with that error.

**Compiled** (`tern/rt_conc.c`): one detached pthread (16 MB stack) per task; a task object holds the closure, the arguments, a mutex + condition variable and the result. A channel is a mutex + condition variable and a linked list of heap nodes. `recv_timeout` is `pthread_cond_timedwait` (real milliseconds, so a slow worker can miss a short timeout; tests use generous ones). `print` takes a process-wide lock after evaluating its arguments, so one `print` is one whole line. Returning from the main program exits the process, whatever tasks are still running or blocked. Deadlocks are not detected: the program hangs (the tests run it under an alarm).

**GC with threads** (`tern/rt_gc.c`): stop-the-world at safepoints. Each thread has a record (stack top, a spilled-register buffer, and its task object as a root while it starts and runs). Once a second thread exists, allocation takes a global heap lock (single-threaded programs never lock). A thread is *safe* (scannable, promising not to touch heap pointers) while it waits: for the heap lock, on a channel, for a join or for the print lock; it spills its callee-saved registers with `setjmp` into its record and publishes its stack pointer first. A collecting thread holds the heap lock, raises `rt_gc_stop`, waits until every other thread is safe, and scans each one's stack from its published stack pointer to its top plus its registers; a thread leaves the safe state only by taking the heap lock, i.e. after the collection. Compiled `while` loops in programs that spawn poll `rt_gc_stop` at the back-edge (three instructions), so a long non-allocating loop in one task does not stall a collection in another. Runtime locks are never held while waiting for a collection. Runtime C threads that never allocate (e.g. data-parallel workers) need nothing; a C thread that is not a task but calls `rt_alloc` is adopted as a mutator for good, and must then wrap every blocking wait in `rt_gc_enter_safe()` / `rt_gc_leave_safe()`, or a collection would wait for it forever. `TERN_GC_STRESS=1` (a collection at every allocation, stopping every thread) is exercised with dozens of allocating threads.

Not yet: deadlock detection in compiled code; per-thread allocation buffers (allocation is serialized, so allocation-heavy tasks scale poorly); a thread per task (no pool), so blocked tasks cost a thread each (fine for thousands); `select` over several channels; bounded channels; the model builtins (`matvec` scratch, the RoPE cache in `rt.c`) are not thread-safe, so tasks should not call them concurrently; a long recursion without loops or allocation does not reach a safepoint.

## Not yet

Static types in the interpreter, fixed-point math for norms and softmax (they are f64 builtins today), the (1,1) "conflict" state (as a fourth, Belnap "both" logic value or in trit vectors), an order on logic (`<` / `<=>` on logic are errors), and tvec slicing / element assignment / ordering. In compiled code, function parameters are monomorphic (a function passed as an argument has one type there, so `fn f(g) { g(1); g("s") }` is rejected), a nested function used before its `fn` statement runs (e.g. by an earlier sibling) is monomorphic.

## Compiled functions are generic

The compiler infers types with let-polymorphism: `fn id(x) { return x }` can be used at int, trit, logic and str in one program, `fn twice(f, x) { return f(f(x)) }` with any `f`, `map` / `filter` / `fold` helpers over lists of any element type, nested or top-level, captured variables included. Each distinct instance gets its own specialized machine code (monomorphization), so `print` and the operators still lower to the type-specific instructions. Type errors are still compile errors, reported at the generic function's operation (`fn show(x) { print(x) }; show([1])`: print is not defined on list[int]).

Nested functions in one block may call each other in any order (mutual recursion such as `is_even` / `is_odd`). As in the interpreter, a function is bound when its `fn` statement runs: calling a sibling before that is the runtime error "undefined name".
