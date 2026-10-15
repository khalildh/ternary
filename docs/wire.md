# wire: tern programs as exact ternary-weight nets

`examples/wire/wire.tern` turns integer programs into neural networks whose weights are all
trits, with no training: the idea of [handwired](https://github.com/chenglou/handwired) (JavaScript
→ matmul + ReGLU over float32), done in tern with exact integers and ternary weights.

## Model

A circuit is a list of wires: inputs, constant cells, and operations. Every operation is a ReGLU
of two affine forms over earlier wires,

    wire = (Σ ±1 · left wires) · relu(Σ ±1 · gate wires)

A plain sum is a ReGLU gated by the constant 1, a constant term is a +1 on a constant cell, and a
coefficient outside -1..1 is written in balanced ternary over a ladder of wires 3^k · x (each
3^k · x is 3^(k-1) · x plus two copies of it). So **every weight is -1, 0 or +1**.

`w_compile` groups operations by depth into layers. A layer is

    v[idx] = (Wl @ v) * relu(Wg @ v)          Wl, Wg: trit matrices over the wire vector v

the shape of a GLU feed-forward block with ReLU in place of SiLU. `w_run` runs the net with the
tensor ops (`trit @ int64`, `scatter_add`); `w_ref` evaluates the circuit one wire at a time on
ints. The tests check both against the same program in plain tern.

## Building blocks

| tern | circuit | layers |
|---|---|---|
| `a + b`, `k * a + c` (any integer k) | `w_add`, `w_lin(c, [(a, k)], c0)` | 1 (+2 per ladder step) |
| `a * b` (two runtime values) | `a·relu(b) - a·relu(-b)`: `w_mul` | 2 |
| `a >= b`, `a > b`, `==` (0 / 1) | `relu(d+1) - relu(d)`, d = a - b: `w_ge`, `w_gt`, `w_eq` | 2 |
| `a <=> b` (-1 / 0 / 1) | `relu(d+1) - relu(d-1) - 1`: `w_cmp` | 2 |
| `if c { on } else { off }` | `off + (on - off)·relu(c)`: `w_select` | 2 |
| `min`, `max`, `abs` | `a - relu(a-b)`, `b + relu(a-b)`: `w_min`, `w_max`, `w_abs` | 2 |
| `&`, `\|`, `-` on logic (true 1, unknown 0, false -1) | min, max, negation: `w_and`, `w_or`, `w_not` | 2 / 1 |
| `table[i]` | one-hot `R(j) - 2R(j+1) + R(j+2)`, R(m) = relu(i-m+1), times the entry: `w_index` | 3 |
| max of a list | tree of `w_max`: `w_max_list` | 2·log2 n |
| a loop | unrolled: every step builds its wires (`gcd_circuit` in the tests) | per step |

Because the values are exact integers, a comparison is exact for every pair of integers with no
declared ranges. Most of handwired's float32 machinery (rounding atoms, sign cascades, the 2^24
limit) isn't needed. Values are int64 in the net: keep them in range.

## Example

```
from wire import w_new, w_input, w_const, w_compile, w_run
import wire
let c = w_new()
let a = w_input(c)
let r = wire.w_select(c, wire.w_gt(c, a, w_const(c, 4)), w_const(c, 10), w_const(c, 12))
let net = w_compile(c)
print(w_run(net, [5])[r])     # 10: a 4-layer net with 16 trit weights
```

`uv run python -m tern examples/wire/demo.tern` prints the size of a few nets (a conditional,
Kleene logic, max of 16, gcd unrolled 20 steps, a polynomial);
`uv run python -m tern.test examples/wire/` runs the tests.

The reverse, a net back into tern source, is [wire_decompile.md](wire_decompile.md)
(`examples/wire/decompile.tern`).

## Limits and next steps

- Both branches always run and loops are unrolled, so a net grows with the steps it takes; a
  `while` loop needs a bound. No strings, lists of runtime length, maps or recursion.
- Layers are dense over the whole wire vector (fine up to a few thousand wires); the operations
  are very sparse, so a sparse or gathered layout is the next step for large circuits.
- Comparisons are step functions: their gradient is 0 almost everywhere, so a compiled net
  would be fine-tuned with trit updates, not backprop through the decisions.
- The other direction: [wire_transformer_programs.md](wire_transformer_programs.md) trains small
  trit-weight transformers (hard attention, ReGLU MLP) and decompiles them into tern programs.
