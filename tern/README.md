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

## Batched products on the GPU (Metal)

`matmul(W, X)` is `Y = W X` for T vectors at once: `X` is an `ints` holding T int8 activation vectors back to back (token t at `[t*cols, (t+1)*cols)`), the result holds T output vectors the same way (length T × rows). `matmul_t(W, E)` is the transposed product `Wᵀ E` (training's backward pass): `E` holds T vectors of length rows, the result T vectors of length cols. T is `len / cols` (resp. `len / rows`); a length that is not a multiple is an error, as is a value outside int8.

| builtin | device |
|---|---|
| `matmul`, `matmul_t` | chosen by `TERN_DEVICE`: `cpu` (default), `gpu`, or `auto` (GPU when rows × cols × T ≥ 2²⁵, roughly T ≥ 57 at 768 × 768) |
| `matmul_cpu`, `matmul_t_cpu` | the NEON matvec kernel once per token (`matmul_t_cpu` first transposes W on the CPU, every call) |
| `matmul_gpu`, `matmul_t_gpu` | the GPU; an error if there is no Metal device |
| `matvec` | NEON, or the GPU (as T = 1) under `TERN_DEVICE=gpu` |

All variants return the same integers, bit for bit (they are exact sums); the interpreter computes them with numpy for every variant. `tests/test_metal.py` checks GPU == CPU == numpy on awkward shapes, int8 extremes and every kernel instance.

How it works (`tern/rt_metal.m`, kernels in `tern/metal/matmul.metal`):

- **Lazy.** Every program links `rt_metal.o` with `-framework Metal -framework Foundation` (Accelerate already loads both at launch, so linking them costs nothing extra). At load time the runtime only installs the matvec hook; the device, queue, kernel library and pipelines are created at the first GPU call (~25 ms with the system's shader cache warm; ~0.7 s the very first time the source is compiled on a machine; the first dispatch then takes a few ms more). `TERN_METAL_LOG=1` prints initialization and per-call times (total, encode, GPU) to stderr.
- **Zero-copy.** The GPU reads the weights in their CPU layout (`trits_t.idx`, see `kernels.py`), reads the activations as the `ints`' int64 data and writes the int64 result straight into a fresh `ints`: no staging copies, no repacking, no weight cache. Buffers are `newBufferWithBytesNoCopy` views of the whole 16 KB pages around an object (pointer rounded down, end rounded up, the object's offset passed as the buffer offset), so objects need no special alignment; the memory is the collector's heap (one mmap, never unmapped) or never-freed malloc blocks (model weights), so those pages stay mapped. The GPU touches only the object's bytes and the CPU waits for the command buffer, so neighbours on a shared page are unaffected. Views are made per call (making them and encoding the dispatch takes ~20-30 µs) and not cached, because a collected object's memory is reused.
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

`examples/forward.tern` greedily generates 20 tokens from the trained `ternary-bitnet` model, one token at a time with a KV cache. The layer structure is written out in the language (norm → q/k/v → RoPE → attention → subln → o_proj → residual → norm → gate/up → SiLU · up → subln → down → residual); numpy-backed builtins do the vector work:

`load_model` (records with `.field` access), `row`, `rmsnorm`, `quantize` (→ `{ints, scale}`), `matvec` + `rescale` (the BitLinear), `fmatvec` (tied output head), `rope`, `attend`, `silu`, `argmax`, `save_floats`. Float vectors support elementwise `+ - * /`, with each other or with a float.

`uv run python -m phase0.check_forward` exports the checkpoint to `data/check/forward/`, runs the program, and compares against MLX in float32: generated tokens position by position, and logits per step.

## Integer-only forward pass

`examples/forward_int.tern` runs the same model with no floating point at run time (I-BERT style): int32 Q16 residual stream, fused RMSNorm + absmax int8 quantization (`inorm`: integer sum of squares, exact integer square root, one division per vector), BitLinear as `matvec` + one integer multiplier and a rounding shift (`irescale`), int16 Q11 q/k/v with a Q14 cos/sin table (`irope`), integer softmax with an exp by shifts + cubic polynomial (`iattend`), a 65536-entry SiLU table (`isilu`), saturating `iadd` / `imul`, and an int8 tied head with per-row scales (`ihead` → int32 Q16 logits, `iargmax`). `load_imodel` reads the integer model; `save_int_rows` saves a list of int vectors.

The spec is `tern/intref.py` (numpy); the interpreter's builtins (`tern/intops.py`) call it, the compiled ones are `tern/rt_int.c`, and all three give bit-identical logits. Formats, ranges, overflow bounds and approximation errors: `docs/integer_spec.md`. `uv run python -m phase0.check_forward_int` exports the integer model to `data/check/forward_int/`, checks intref == interpreter == compiled, and reports tokens and validation loss against the float model (20 / 20 tokens, loss gap < 1e-4 nats).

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

## Training kernels: the BitLinear backward pass and the integer trit update

Builtins for float-free training of y = W x (W: out × in trits, x: int8 per token, T tokens), in `tern/rt_train.c` (NEON intrinsics) and `tern/trainops.py` (numpy reference, bit-exact; `tests/test_train_kernels.py`). Token batches are flat `ints`, token-major.

| builtin | result |
|---|---|
| `matvec_batch(W, X)` | Y[t] = W X[t] for T tokens (the forward kernel once per token) |
| `transpose_trits(W)` | Wᵀ as a new trits value (×2 weight memory) |
| `matvec_t(W, E)` | dX[t] = Wᵀ e[t], int8 e, walking W's forward layout transposed (no copy) |
| `outer_acc(E, s, X)` | dW = Σ_t s_t e_t ⊗ x_t (out × in, row-major), E: trits T × out, s: int per token, X: int8 |
| `outer_acc8(E, X, out)` | the same with int8 errors (no scale), via SDOT: **uses multiplies**, a comparison point |
| `train_state(W, seed)` | 2-trit accumulators (int8 levels −4..4) + running normalizer + PRNG seed |
| `trit_update(W, S, G, eta, gamma)` | one integer update step from a materialized gradient; mutates W in place; returns flips |
| `trit_update_fused(W, S, E, s, X, eta, gamma)` | the same step with G = outer_acc(E, s, X) computed tile by tile, never materialized |
| `acc_ints(S)`, `trits_ints(W)`, `train_stats(S)` | inspection: accumulators / trits row-major; [t, flips, rms Q8, K, S] |

**dx = Wᵀ e.** Two routes: a transposed copy in the lookup layout fed to the forward kernel (same speed as the forward pass), or `matvec_t`, which decodes each index byte into ± masks with TBL and accumulates (e & plus) − (e & minus): the reduction runs across bytes, so no table trick, and it is ~5× slower. Keep the copy if 2 bits/weight more memory is acceptable.

**dW = Σ s_t e_t ⊗ x_t.** For input column c, dW[:, c] = Eᵀ(out × T, ternary) · v_c with v_c[t] = s_t x_t[c]: Eᵀ is packed like a forward weight matrix (3 tokens per index byte, rows in blocks of 64), v_c is split into balanced base-16 digits (2 when all s·x fit int8, 4 for int16) and each column is the forward kernel over T/3 groups, with int32 output tiles of 64 rows. The fused update consumes those tiles directly (`docs/integer_update.md`).

`uv run python -m tern.bench_train` (single thread, M4 Pro; GOPS = 2·out·in·T / time):

| kernel | 768×768 T=1 | T=16 | T=512 | 2048×768 T=512 | 768×2048 T=512 |
|---|---:|---:|---:|---:|---:|
| forward W x | 4.8 µs (245) | 75 µs (251) | 2.48 ms (244) | 5.88 ms (274) | 6.31 ms (255) |
| dx: Wᵀ copy + forward kernel | 4.8 µs (247) | 79 µs (240) | 2.41 ms (251) | 6.72 ms (240) | 5.65 ms (285) |
| dx: `matvec_t` (walk) | 26 µs (45) | 359 µs (53) | 11.4 ms (53) | 31.6 ms (51) | 26.8 ms (60) |
| dW: `outer_acc` (int8 x) | 180 µs (6.6) | 198 µs (95) | 2.16 ms (280) | 6.07 ms (265) | 5.73 ms (281) |
| dW: `outer_acc`, int16 s·x | 283 µs (4.2) | 315 µs (60) | 4.31 ms (140) | 11.5 ms (141) | 11.3 ms (142) |
| dW: `outer_acc8` (SDOT) | 95 µs (12.5) | 93 µs (202) | 1.52 ms (396) | 4.55 ms (354) | 4.18 ms (385) |
| fused gradient + update | 593 µs (2.0) | 610 µs (31) | 2.54 ms (238) | 6.76 ms (238) | 6.83 ms (236) |
| unfused: `outer_acc` → ints → `trit_update` | 1.57 ms | 1.78 ms | 4.02 ms | 11.9 ms | 10.9 ms |

At T ≥ a few hundred tokens the ternary dW kernel runs at the forward kernel's rate and the fused update adds ~20% on top; at small T every dW kernel is bound by writing / updating out·in outputs (~0.3 ns per weight for the gradient, ~0.7 ns for the update).

## Not yet

Static types in the interpreter, the (1,1) "conflict" state (as a fourth, Belnap "both" logic value or in trit vectors), an order on logic (`<` / `<=>` on logic are errors), and tvec slicing / element assignment / ordering. In compiled code, function parameters are monomorphic (a function passed as an argument has one type there, so `fn f(g) { g(1); g("s") }` is rejected), a nested function referenced by a non-`fn` statement before its definition group is complete (e.g. `fn a() { return b(1) }; print(b("s")); fn b(x) { ... }`) or re-bound / assigned in its block is monomorphic.

## Compiled functions are generic

The compiler infers types with let-polymorphism: `fn id(x) { return x }` can be used at int, trit, logic and str in one program, `fn twice(f, x) { return f(f(x)) }` with any `f`, `map` / `filter` / `fold` helpers over lists of any element type, nested or top-level, captured variables included. Each distinct instance gets its own specialized machine code (monomorphization), so `print` and the operators still lower to the type-specific instructions. Type errors are still compile errors, reported at the generic function's operation (`fn show(x) { print(x) }; show([1])`: print is not defined on list[int]).

Nested functions in one block may call each other in any order (mutual recursion such as `is_even` / `is_odd`), and stay generic: a block's nested functions form definition groups (strongly connected components of their call graph, as at top level), so a helper defined after its caller can be used there at int and str. As in the interpreter, a function is bound when its `fn` statement runs: calling a sibling before that is the runtime error "undefined name".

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
- `==` / `!=` are structural on records, sum values and tuples of the same type, and allowed when every component type supports `==` (int, trit, logic, float, tvec, tfloat / rational / decimal, other user types and tuples): so not with str, list or fn fields (a compile error; a run-time error in the interpreter). `<`, `<=>` ... are not defined on them.
- `print` shows `Point { x: 1, y: 2 }`, `Some(Rect(1.0, 2.0))`, `None`, `(1, "s", '+')`: strings inside a value are quoted. The compiler rejects printing values that contain lists or functions (as for lists themselves).

**Prelude** (in `tern/datatypes.py`, available to every program; a user definition of the same name wins): `type Option[a] = Some(a) | None`, `type Result[a, e] = Ok(a) | Err(e)`, and `unwrap_or(o, d)`, `is_some`, `is_none`, `map_option(o, f)`, `and_then(o, f)`, `ok_or(o, e)`, `is_ok`, `is_err`, `result_or(r, d)`, `map_result(r, f)`, `map_err(r, f)`, `and_then_result(r, f)`, `ok(r)` (→ Option). A missing value is `None`; `unknown` stays the logic value.

**Types in the compiler.** Hindley-Milner as for the rest: `Option[a]` is a type constructor, constructors are instantiated afresh at each use, field access and `.0` wait until the operand's type is known, and generic functions over user types are monomorphized as usual. The interpreter is dynamically typed and does not check field annotations (a program that compiles behaves identically in both; `P { x: 1.5 }` for `x: int` is a compile error but runs in the interpreter).

**Compiled representation.** Values are 8-byte slots. A record is an `rt_alloc` object with its fields in declaration order; a tuple likewise; a sum value is `{tag, fields...}` with tag = the constructor's index; a constructor without fields is a static `{tag}` object in the data section (outside the collector's heap, so ignored by it). A match evaluates the subject once, keeps it on the stack while each arm is tested (tag and literal compares along the pattern's path), binds the arm's variables like `let`s (heap boxes when captured), evaluates the guard, then runs the arm. `print` and `==` call helpers generated per ground type (`_tprintN`, `_teqN`); a constructor used as a function value is a static closure of a generated `_tk_Type_Ctor`.

Not yet: field assignment, or-patterns, string literal patterns, exhaustiveness-aware unreachable-arm warnings, type annotations outside `type` declarations, traits / type classes (so no `==` or `print` overloading per type), and a `?` operator for `Result`.
