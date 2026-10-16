# Adaptive programs: specs, knobs, objectives (`import adapt`)

`tern/std/adapt.tern` adapts the Ink language's ideas to tern: a program states what must stay the same, what
may change, and what "better" means, and lets the program rewrite itself toward that.
(Ink: https://github.com/siliconjungle/ink-lang. It keeps checked contracts, `trainable state`, `learn change`
actions and programmable objectives. Reference: LANGUAGE.md §34. Demo: `examples/adapt_demo.tern`. Tests:
`tests/test_adapt.py`.)

## The three parts

| question | Ink | tern (`adapt`) |
|---|---|---|
| what is a valid program? | `ensures`, approximation contracts (`within absolute`, `relative`, `ulps`) | `Spec` / `SeqSpec` values: `Exact`, `OneOf`, `Within`, `Near`, `Sign`, `AnyInt`; `Equal`, `Unordered`, `Ascending`, `Descending`, `Each`, `Length`, `Every` |
| what may change? | `trainable state`, `--freeze-roots` | knobs: ints in `[lo, hi]` (trit knobs: -1..1), each free or frozen (`fixed`, `freeze`, `thaw`) |
| what is better? | an ordinary Ink objective fn, retargetable | any function of the knob values, lower is better; `weighted(terms, weights)` with weights the program holds |

**Loosening** is the point of the spec types. `Exact(y)` is ordinary equality. `OneOf`, `Within` and `Near`
accept more values, `Sign` keeps only the direction (a ternary contract: `'-'`, `'0'` or `'+'`), and `AnyInt`
drops the constraint. On lists, `Unordered` drops the order and keeps the items, while `Ascending` keeps an
order and not the items. Every looser spec admits more programs, and some of those are cheaper. In the demo,
the 3-instruction program for `3x + 2` becomes 2 instructions under `Near(3x + 2, 1)`.

**Graded validity.** `miss(spec, v)` is not just pass/fail. It is the distance to the nearest valid value
(for lists, the number of offending items or positions), so an invalid program has a direction to improve in.
The learner minimizes the pair `(total miss, objective)` lexicographically. Validity always comes first. Once
every spec holds, no change that breaks one is ever accepted, and only the objective moves. That is the
counterpart of Ink's "learned scores cannot waive exact semantics".

**Frozen vs free.** A frozen knob is part of the program that must stay the same. The learner never writes it.
`thaw(k, i, lo, hi)` makes it learnable again, and `freeze_all` fixes a learned program in place.

**Changing the objective.** The objective is an ordinary value, so a program can rebuild it, change the data
it reads (the demo raises the price of `inc`, and the learner moves from `tri inc inc` to `inc tri dec`), or
keep its weights in knobs of its own. The specs stay fixed through all of this, so a new objective can only
choose among programs that are still valid.

## The learner

`learn(k, miss_fn, score_fn, rounds)` is deterministic coordinate search:
1. Each round tries every candidate value of every free knob in turn and keeps the best. Small ranges (≤ 9
   values) are tried in full. Larger ones are tried at the current value ±1, ±2, ±4, … plus both ends.
2. When no single change helps, it tries every pair of free knobs. This only applies while there are at most
   24 free knobs (`learn_with` sets the limit) and keeps the best pair.
3. It stops after a round that changes nothing, or after `rounds` rounds.

`explore(k, m, s, rounds, tries, kick, seed)` is iterated local search, for programs several changes away.
It sets `kick` random free knobs to random values, learns again, and keeps the result if it is better. Its
PRNG is internal and seeded, so it does not touch `rand_seed`.

Both are written in tern without randomness from the runtime, so a program learns the same knob values
interpreted and compiled.

## Demo (`examples/adapt_demo.tern`)

```text
exact 3x+2      : valid true, price 3: tri inc inc
3x+2 within 1   : valid true, price 2: tri inc
sign of 3x+2    : valid true, price 2: dbl inc
exact, s0 = neg : valid true, price 5: neg neg tri inc inc
s0=4* s1=4 s2=5 s3=1 s4=1
exact, inc costs 3: valid true, price 5: inc tri dec
sorting network: valid true, 5 comparators: 0<1 2<3 0<2 1<3 1<2
[-1, 2, 3, 7] [-5, 0, 9, 9]
```

The sorting network has 12 trit knobs, one per comparator slot: `'+'` sorts the pair up, `'-'` sorts it down
and `'0'` leaves the slot empty. It is learned against `Every([Ascending, Unordered(input)])` on the 16 0/1
inputs (the 0-1 principle), with the number of comparators as the objective. It finds 5 comparators, the
optimum for 4 inputs.

## Not (yet) here, compared to Ink

- **No proofs.** Specs are checked on the cases a program supplies (exhaustively when the input domain is
  small), not proved for all inputs.
- **No syntax.** Knobs are a library, not a `trainable` / `learn` declaration checked by the compiler, so
  nothing stops ordinary code from writing `k.vals`.
- **No rewrite database or backend selection.** That would be the compiler's job. It could pick among
  equivalent lowerings (CPU / `parallel for` / GPU) by measured cost.
- **Search only.** The learner does not use gradients. tern's gradient-driven trit update
  (`examples/trit_update.tern`) and `grad` in tensor equations (§33) cover differentiable programs.
