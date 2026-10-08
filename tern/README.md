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

Builtins: `print`, `tern(x)` (to `0t` text), `sign(x)` (int → trit), `int(t)` (trit → -1/0/1, float → nearest int; not defined on logic), `logic(t)` (trit → logic), `trit(l)` (logic → trit), `float(n)`, `len`, `push`, `abs`, `min`, `max`, `INT_MAX`, `ints_zeros(n)` / `floats_zeros(n)` (an int / float vector of n zeros).

Element assignment `a[i] = v` works on lists, int vectors (`ints`, v must be an int) and float vectors (`floats`, v must be a float), with the same index rules and message as reading (`index 5 out of range for length 3`). The array, the index and the value are evaluated in that order, then the index is checked. tvec values stay immutable (`t[i] = ...` is an error). Compiled code calls `rt_list_set` / `rt_ints_set` / `rt_fvec_set` in `tern/rt_par.c`; float vectors can also be indexed in compiled code now.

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
- It may not assign outside variables or the loop variable, nest another parallel loop, define functions, `return`, `print`, `push`, build lists, use fields, index anything but a variable (`a[j][k]`), or call anything except the pure builtins `abs min max sign int float logic trit len tvec_get tvec_len tvec_count tvec_all tvec_any` (no user functions or closures yet). The compiler also rejects any value that is not an int / float / trit / logic apart from outside arrays used directly by indexing / `len` / `tvec_*` (so `tfloat` arithmetic or `v & w` on tvecs, which allocate, are errors). Together these mean **a body never allocates**.
- Aliasing is checked when the loop starts: if an array written in the body is the same object as another array variable the body uses (`let b = a`, then write `a[i]` and read `b[...]`), it is a run-time error, identical in the interpreter and compiled code.

If an iteration fails (index out of range, division by zero, an unknown condition), the program stops with that error. The interpreter (and the GPU path, see below) reports the lowest failing i; on the CPU path, when several iterations fail, which message is printed is unspecified.

### CPU: `parallel for`

The compiler outlines the body as a function `body(ctx, i)`, snapshots the outside variables it reads into a context array (they cannot change during the loop: the body cannot assign them, and array contents are only written element-wise at `i`), and calls `rt_par_for` (`tern/rt_par.c`), which splits the range into ~8 contiguous chunks per core and runs them with GCD `dispatch_apply`. Because the body never allocates, worker threads never enter the garbage collector, and the calling thread is blocked in `dispatch_apply` (running chunks itself), so nothing allocates during the loop: CPU threading is safe with today's single-threaded GC, and stays safe with a thread-safe one.

### GPU: `gpu parallel for`

The compiler also translates the body to a Metal Shading Language kernel (`tern/msl.py`), one thread per iteration, embedded in the executable as source; `tern/rt_gpu_lang.m` compiles it at first use (cached per process by a hash of the source; the first loop pays ~30-100 ms of Metal compile), wraps the arrays as `MTLBuffer`s and dispatches n threads, then waits.

- Supported on the GPU: int, trit and logic values (all held as `long`, -1 / 0 / +1 for trits and logic, as on the CPU), arrays `ints`, lists of int / trit / logic (read and write), `tvec` (read), the operators on those types, `if`, `while`, `match`, and `abs min max sign int(trit) logic trit len tvec_get tvec_len`. Anything else is a compile error naming the construct.
- **Ints are bit-identical to the CPU**, including the symmetric 40-trit wrap, which the kernel implements exactly in 64-bit arithmetic (Metal has no 128-bit integers): `+` / `-` detect leaving the ±INT_MAX range and add or subtract 3^40 modulo 2^64 (exact, since the wrapped result fits); `*` splits both operands around 3^20 (`a = a1·3^20 + a0`, balanced), drops the `a1·b1·3^40` term, reduces the cross term modulo 3^20 and adds `a0·b0`, with every intermediate below 2^63; `/` `%` round to nearest (ties toward zero) as on the CPU; `<<` `>>` are `*` `/` by 3^k; `&` `|` `rot` go digit by digit. `tests/test_parallel.py` checks every operator on random and extreme operands against the interpreter.
- **Floats are not allowed in GPU loops** (compile error): Metal has no f64, and f32 would silently change results. Use `parallel for` (CPU, exact f64) for float bodies.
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

## Not yet

Static types in the interpreter, fixed-point math for norms and softmax (they are f64 builtins today), the (1,1) "conflict" state (as a fourth, Belnap "both" logic value or in trit vectors), an order on logic (`<` / `<=>` on logic are errors), and tvec slicing / element assignment / ordering. Parallel loops cannot call user functions yet (on the GPU they would have to be non-recursive), write a tvec, or run floats on the GPU. In compiled code, function parameters are monomorphic (a function passed as an argument has one type there, so `fn f(g) { g(1); g("s") }` is rejected), a nested function used before its `fn` statement runs (e.g. by an earlier sibling) is monomorphic.

## Compiled functions are generic

The compiler infers types with let-polymorphism: `fn id(x) { return x }` can be used at int, trit, logic and str in one program, `fn twice(f, x) { return f(f(x)) }` with any `f`, `map` / `filter` / `fold` helpers over lists of any element type, nested or top-level, captured variables included. Each distinct instance gets its own specialized machine code (monomorphization), so `print` and the operators still lower to the type-specific instructions. Type errors are still compile errors, reported at the generic function's operation (`fn show(x) { print(x) }; show([1])`: print is not defined on list[int]).

Nested functions in one block may call each other in any order (mutual recursion such as `is_even` / `is_odd`). As in the interpreter, a function is bound when its `fn` statement runs: calling a sibling before that is the runtime error "undefined name".
