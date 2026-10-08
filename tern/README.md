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
| trit | `'-'`, `'0'`, `'+'` | `'0'` doubles as Kleene "unknown"; `'+'` / `'-'` are true / false |
| float | `1.5` | hardware f64; mixing with int in an operator is an error, so use `float(n)` / `int(x)` (rounds to nearest) |
| list | `[1, 2]`, `a[i]`, `push(a, v)`, `len(a)` | |
| str | `"..."` | only for `print` and file paths |

## Operators

| op | on trits | on ints |
|---|---|---|
| `a & b`, `a \| b` | min / max (Kleene AND / OR) | applied to each of the 40 trits |
| `-a` | negate (Kleene NOT) | negate (flips every trit) |
| `rot a` | `-` → `0` → `+` → `-` | applied to each of the 40 trits |
| `<` `<=` `>` `>=` `==` `!=` | `'+'` or `'-'` (order `- < 0 < +`) | `'+'` or `'-'` |
| `a <=> b` | `'-'`, `'0'` or `'+'` | `'-'`, `'0'` or `'+'` |
| `+ - *` | — | wrap symmetrically (keep the low 40 trits) |
| `a / b`, `a % b` | — | quotient rounded to nearest (ties toward zero); balanced remainder, \|r\| ≤ \|b\|/2 |
| `a << k`, `a >> k` | — | trit shifts; `>>` truncates, which in balanced ternary is round-to-nearest |

Binding from loosest to tightest: `|`, `&`, comparisons (they don't chain), `+ -`, `* / %`, `<< >>`, then unary `-` and `rot`. Mixing ints and trits in one operator is an error.

## Control flow

```
let x = 0t+-0+
fn sign_word(n) {
    return match n <=> 0 { '-' => "negative", '0' => "zero", '+' => "positive" }
}
if x > 10 { print("big") } else { print("small") }
while x > 0 { x = x - 1 }
```

- `match` is an expression. A match over trits must cover all three values or include `_`. A match over ints must include `_`.
- `if` and `while` take a trit. A condition of `'0'` (unknown) is a runtime error, so unknown values must go through `match`.
- Functions are first-class closures. Blocks are lexically scoped.

Builtins: `print`, `tern(x)` (to `0t` text), `sign(x)` (int → trit), `int(t)` (trit → -1/0/1, float → nearest int), `float(n)`, `len`, `push`, `abs`, `min`, `max`, `INT_MAX`.

## Software numbers: tfloat, rational, decimal

Interpreter-only for now (`tern/numbers.py`); there are no literals, so values come from constructor builtins.

| type | value | precision | rounding | shown as |
|---|---|---|---|---|
| `tfloat` | m × 3^e, m balanced ternary | 40 trits of mantissa, unbounded exponent | to nearest = dropping low trits; exact ties (only for denominators with a factor 2) go toward zero | `0t0.+ (~0.333333333333)`, `0t+.-0*3^-60 (~...)` when long; `=` instead of `~` when the decimal is exact |
| `rational` | p/q | exact | none; always reduced, q > 0 | `-3/2`, `2/1` |
| `decimal` | m × 10^e | 28 significant digits, unbounded exponent | round-half-even | `3.305`, `1e+40`, `-1.2e-13` |

- Each `+ - * /` computes the exact result and rounds it once, so results are correctly rounded. Values are canonical (no trailing zero digits), so `==` is plain value equality.
- `1/3` is exact as a tfloat (`0t0.+`); `1/2` is not (it is `0.+++...` truncated to 40 trits). `decimal(0.1) + decimal(0.2) == decimal(0.3)` is `'+'`.
- Comparisons return trits and `<=>` is three-way, as for ints. `-x` negates. `%`, `&`, `|`, `<<`, `>>` are errors.
- Mixing any two numeric types in one operator is an error, as for int/float; convert explicitly.

Conversions: `tfloat(x)`, `decimal(x)`, `rational(x)` accept an int, float, tfloat, rational or decimal (rounded into the target type; `rational` is exact) or a string (`"0t+.-"`, `"-1.25"`, `"3e5"`, `"1/3"`). `decimal(float)` uses the float's shortest round-trip text, so `decimal(0.1)` is exactly 0.1; `tfloat(float)` and `rational(float)` use the float's exact binary value. `rational(a, b)` takes two ints. `int(x)` rounds to nearest with ties to even (like `int(float)`) and wraps to 40 trits; `float(x)` is the nearest f64.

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

## Not yet

Static types in the interpreter, compiling `tfloat` / `decimal` / `rational`, fixed-point math for norms and softmax (they are f64 builtins today), and the (1,1) "conflict" state.
