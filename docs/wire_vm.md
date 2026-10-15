# wire VM: loops as steps of a ternary step machine

[wire](wire.md) compiles integer tern programs into exact nets of trit-weight ReGLU layers, but a loop is
unrolled: every iteration builds its own layers (gcd for 20 steps is 80 layers), a `while` needs a static
bound, and there is no memory of runtime length. `examples/wire/vm.tern` adds a **step machine**: the loop
body is compiled once into a constant-size step net, the machine state is fed back step after step, and
memory is attention over the history of writes, so a program runs for as many steps as its data needs. It is
the idea of [Transformer VM](https://github.com/AbdelStark/llm-provable-computer) (after Percepta's "Can LLMs
Be Computers?"): one decoding step is one machine step, the feed-forward layers are the instruction, and a
memory read is an attention head whose argmax is the latest write. Here everything is wire's: trit weights,
integer activations, exact.

| part | file |
|---|---|
| the builder, the step net, the attention memory, the runner | `examples/wire/vm.tern` |
| loop programs (gcd, Fibonacci, sum / max, bubble sort, histogram) and their plain tern references | `examples/wire/vm_progs.tern` |
| a small accumulator ISA on the same machine: assembler, step net, reference interpreter, programs | `examples/wire/vm_isa.tern` |
| demo: sizes, verification on many inputs, long runs, unrolled vs step machine | `examples/wire/vm_demo.tern` |
| tests | `examples/wire/test_vm.tern`, `tests/test_wire_vm.py` |

```sh
uv run python -m tern examples/wire/vm_demo.tern quick   # sizes and a few hundred checked steps (~30 s)
uv run python -m tern examples/wire/vm_demo.tern         # everything (~2.5 minutes in the interpreter)
uv run python -m tern.test examples/wire/test_vm.tern    # 9 tests, ~8 s
```

## Design

### The state and the step net

The machine state is a few integer variables plus the step counter `t`. A program is a loop

    while cond(state) { state, writes = body(state, reads) }

and the **step net** is one wire circuit from the current state to the next: its inputs are the state
variables, its outputs the next state, the halt flag and the keys and values of the step's memory writes. It
is built with wire's builders, so it is a stack of layers `v[idx] = (Wl @ v) * relu(Wg @ v)` with trit
`Wl`, `Wg`, compiled once; its size does not depend on how many steps run. `vm_build` closes the body:

- next state = `w_select(cond, body's next state, state)` for every variable the body changes: once `cond`
  is 0 the state is a fixed point (a halted machine keeps decoding the same state);
- `t' = t + cond`, the halt flag `1 - cond`;
- each write slot's enable is multiplied by `cond` (`en · relu(cond)`, one ReGLU).

The runner (`vm_run`) feeds the next state back until the halt flag is 1 (or a step limit) and records the
state of every step (with `snap`, also the whole memory, read back through the attention).

Seen as a transformer, a step is one decoded token: the residual stream is the wire vector (as in
[wire_graft.md](wire_graft.md)), the wire layers are the FFN blocks, the attention reads sit between them, the
state is what the next token's embedding carries, `t` is its position, and the write slots are the KV rows the
token appends.

### Memory as attention

Every step appends one KV row per write slot (W slots per step, fixed by the program), to a cache that starts
with one row per memory cell (the initial memory, like a prompt). For a write of value `x` to address `a` at
step `t` in slot `w`:

    key   = (ks - B a², B a, B a)       ks = W t + w (the key step; the prompt rows have ks = -1), B = 2^24
    value = x

A disabled slot writes to `NOADDR = -1`, outside the memory (`w_select(en, a, -1)`). The key is computed by
the step net itself: `B a` is `w_mul` of `a` with a constant cell holding B, `B a²` another `w_mul`, so the
key projection stays trit-weighted. A **read** of address r queries with `(1, r, r)`:

    score = ks - B a² + 2 B r a = ks - B (r - a)² + B r²

`B r²` is the same for every row, so the order of the scores is that of `ks - B (r - a)²`: rows of address r
score their key step, every other address loses at least B, which is larger than any key-step span (the
runner asserts `W · steps < B`). The argmax is the **latest write to r**, and a later slot of the same step
wins. The scores go through the integer softmax of [integer_spec.md](integer_spec.md):
`p = iexp(clamp((s - max s) · 32, -64, 0) · 2^16)`. A gap of 1 becomes 32 > 30.5, where `iexp` underflows to
exactly 0, so `p` is exactly one-hot; `w = p / Σp` is then exactly 1 at the argmax and 0 elsewhere, and the
read is `Σ w · value`, the value bit for bit (the runner asserts one-hotness on every read; normalizing before
the weighted sum keeps values up to int64 without the Q30 product overflowing). This is the 2D-key trick of
Transformer VM (their key `(step, value)` per address, query direction `[1, 0]`) folded into one cache for all
addresses by the quadratic address penalty.

**Reads can depend on computed values.** A read's address is a wire computed at some layer d (d = 0: a state
variable); the read happens right after layer d and fills a wire that later layers use: attention sub-layers
between the FFN layers, as many stages as the body's chain of dependent reads (the histogram's
`a[n + a[i]]` reads twice in two stages). All reads of a step see the memory as of the start of the step; its
writes land together at the end. A read outside the memory returns the nearest address's latest write and is
an error unless the step halts (`a[i]` at `i == n` in the halting step of a loop is harmless: its value is not
used).

### Front end: a loop body (b), and an ISA on top (a)

The task allowed (a) a small ISA (LOAD / STORE / ADD / JZ ..., like Transformer VM's) compiled from assembly,
and / or (b) compiling a tern-level `while` loop with a few int variables and an array directly. **(b) is the
core**: wire's builders already compile straight-line integer code with `if`s (`w_select`), comparisons and
products into exact layers, so a loop body is just a circuit; the step machine only adds the state feedback,
the halt, and memory (`vm_read`, `vm_write_if`). A program is written with the builders as a body over the
state (`vm_progs.tern`):

```
fn gcd_prog() -> Prog {                     # while a != b { if a > b { a = a - b } else { b = b - a } }
    let m = vm_new(["a", "b"], 0)           # state variables, memory cells
    let c = m.c
    let a = vm_var(m, "a")
    let b = vm_var(m, "b")
    let gt = w_gt(c, a, b)
    vm_set(m, "a", w_select(c, gt, w_sub(c, a, b), a))
    vm_set(m, "b", w_select(c, gt, b, w_sub(c, b, a)))
    return vm_build(m, vm_ne(c, a, b))      # the loop condition
}
```

(There is no parser from tern source: the body is written with the builder calls, as wire's other circuits
are. Nested loops are flattened by hand into one loop over more state, as the bubble sort's `i`, `j`.)

**(a) is a front end over (b)** (`vm_isa.tern`): an accumulator machine with an index register, 18
instructions (`LDI ADDI LD LDX ADD ADDX SUB SUBX ST STX TAX TXA INX JMP JZ JNZ JNEG HALT`), one memory read
and one write slot per step, assembled from text with labels. Its state is the program counter as a one-hot
over the P instructions plus `acc` and `x`, and its step net is one body built by `isa_build`:

- every instruction's transition is gated by its pc bit, `(transition) · relu(pc_i)`: one ReGLU per
  distinct transition (instructions with the same transition share one, the gate being the sum of their pc
  bits), summed: the "FFN is the instruction" of Transformer VM;
- the read address is `Σ a_i · relu(pc_i)` (direct) / `(x + a_i) · relu(pc_i)` (indexed), the write enable
  the sum of the store instructions' pc bits;
- the next pc one-hot: `pc_i` moves to `i + 1`, to the target of a `JMP`, or for a conditional jump
  `f · relu(pc_i)` to the target and `(1 - f) · relu(pc_i)` to `i + 1`, with the flag `f = [acc == 0]` or
  `[acc < 0]` (`w_eq`, `w_lt`, computed from acc every step instead of stored).

Doing (b) first and (a) on top kept one machine (one runner, one memory, one verification) and made the
comparison direct: the same gcd as a loop body is 1 step per iteration and a 21-op net; as ISA code it is 6-8
steps per iteration on a 78-op net (an interpreter's dispatch overhead, like any VM).

## Results

### Sizes (constant whatever the number of steps)

| program | FFN layers | ops | trit weights | wires | reads (stages) | write slots |
|---|---|---|---|---|---|---|
| gcd by subtraction | 6 | 21 | 69 | 27 | 0 | 0 |
| Fibonacci | 4 | 13 | 40 | 21 | 0 | 0 |
| sum and max of an array | 4 | 15 | 46 | 24 | 1 (1) | 0 |
| bubble sort (two loops as one) | 11 | 49 | 140 | 59 | 2 (2) | 2 |
| counter histogram `a[n + a[i]] += 1` | 9 | 20 | 56 | 28 | 2 (2) | 1 |
| ISA gcd (12 instructions) | 9 | 78 | 235 | 98 | 1 (1) | 1 |
| ISA Fibonacci (15) | 9 | 92 | 281 | 117 | 1 (1) | 1 |
| ISA array sum (11) | 9 | 76 | 228 | 95 | 1 (1) | 1 |

Of these, the halt / select wrapper costs 2 layers and 2 ops per changed variable, and each write slot about
ten more ops for its key (the enable, `w_select` of the address, two `w_mul`, the key step). The memory size does not change the net.

### Verification

Every check runs the step net and the plain tern program (the loop written with `while` and a list, or the
ISA's reference interpreter `isa_ref`) and compares the **whole trace**: the state of every step, the halting
step included, and with `snap` the whole memory at every step (each cell read back through the attention); at
the end, the memory read back through the attention equals the reference's. `vm_demo.tern` (seeded):

| check | runs | steps compared | equal |
|---|---|---|---|
| gcd, all pairs a, b in 1..24 | 576 | 3804 | yes |
| Fibonacci, n = 0..90 (F(90) = 2880067194370816120) | 91 | 4095 | yes |
| sum / max, random arrays of length 1..20, memory every step | 30 | 305 | yes |
| bubble sort, random arrays of length 2..10, memory every step | 30 | 871 | yes |
| histogram, random arrays of length 1..20, 5 counters, memory every step | 30 | 320 | yes |
| ISA: gcd on 144 pairs, Fibonacci n = 0..11, sum on 15 arrays, memory every step | 171 | 6743 | yes |
| gcd(1, 3000) | 1 | 2999 | yes |
| gcd(9973, 3) | 1 | 3326 | yes |
| sum / max of 1000 values (1000 memory cells) | 1 | 1000 | yes |
| bubble sort of 40 values (1679 KV rows at the end) | 1 | 819 | yes |
| histogram of 1000 values into 8 counters | 1 | 1000 | yes |
| ISA gcd(1, 500) | 1 | 3996 | yes |

Every memory read was exactly one-hot (asserted on each). The tests (`test_vm.tern`) cover the same on
smaller cases, the read on a hand-made cache (latest write wins, disabled rows never win, probabilities
exactly one-hot), that the halted state is a fixed point, and the net sizes.

### Unrolled vs step machine (gcd)

| | layers | ops | trit weights |
|---|---|---|---|
| unrolled, 1 step | 4 | 12 | 38 |
| unrolled, 100 steps | 400 | 1200 | 3800 |
| unrolled for all inputs in 1..3000 (gcd(1, 3000) needs 2999 steps) | 11996 | 35988 | 113962 |
| step machine, any inputs, any number of steps | 6 | 21 | 69 |

The unrolled net also runs all of its steps on every input and needs the bound in advance; the step machine
runs `steps × 6` layers, the steps the input needs (its 2 extra layers per step are the halt select). For
programs with memory there is no unrolled form at all (wire has no runtime-indexed writes).

### Cost of a memory read

Dense attention: a read is a `(n, 3) @ 3` product, an `iexp` and a weighted sum over the `n = M + W · t`
rows of the cache, so O(n) per read and O(W T²) over a run of T steps for programs that write every step.
In the interpreter a step costs about 1.2 ms for gcd (no memory), 9 ms for sum / max over a 1000-row cache,
11 ms for the histogram (2 reads over up to 2000 rows); the asserts on each read are included. Transformer
VM keeps each address's history as a convex hull and reads in O(log n); the same works here (the keys are 2D
points `(ks - B a², B a)` and a query is the direction `(1, 2r)`, so the argmax lies on the upper hull), but
it is not implemented: it is a runner-side index, not part of the net.

## Limits

- **Ranges.** Values are int64 inside the net (products wrap silently: keep values in range, as in wire).
  The key step must stay below B = 2^24: W · steps < 16.7M (asserted). Addresses must be in 0..M-1 except in
  the halting step (asserted). Scores are about `3 B M²` and are scaled by 32 before the clamp: fine for memories up to ~10^4 cells.
- **Within a step** reads see the memory as it was at the start of the step; a body that needs to read its
  own write splits it over two steps with a phase variable (or forwards the value with `w_eq` / `w_select`).
  The order of writes in a step is the slot order.
- **Programs**: one loop over a fixed set of int variables and one memory; nested loops are flattened by hand,
  no calls / recursion (the ISA has no `CALL` / stack: one could add them with `x` as a stack pointer), no
  parser from tern source to the builder calls. The ISA's pc is one-hot (P state wires); an integer pc would
  need a `w_onehot` decode (3 layers) per step.
- **Halting** is read by the runner from the halt wire (in a language model: emitting a stop token); the net
  itself keeps producing the same state after the halt.
- **Speed**: the interpreter runs ~800 steps / s on the small nets without memory (gcd(1, 3000): 3.5 s); the runner is the plain tensor loop
  (no compiled ARM64 run was possible on this machine, the compiled tests are skipped on x86).
- The read's hard attention is exact by construction (scale, B, one-hot normalization); it is not a softmax
  that training could sharpen. Learning such a machine (the step net or the memory heads) with the trit update
  is open, see [wire.md](wire.md) for what recovery of compiled nets does and does not do.
