# ReGLU gates: gate-level footprints, cuts and compiled decisions

Below heads, cache entries and FFN codes, the recurrent ReGLU toy ([reglu_lens.md](reglu_lens.md)) is 5,908,241
individual gates `v = L · ReLU(G)`. This page asks what the gate level shows that coarser units can't. It uses the case
study of the lens: `nested(0 + 12)` (clean, the root writes 12) against `nested(0 + 16)` (corrupted, the root writes 4).
Everything runs on the shipped inline archive and the provenance sidecar, and every number is exact.

- Code: [tfs/reglu_gates.py](../tfs/reglu_gates.py).
- Tests: [tests/test_reglu_gates.py](../tests/test_reglu_gates.py), 5 tests, ~10 s.
- Results: [results/reglu_gates/gates.json](results/reglu_gates/gates.json); per-tick figure data
  [footprint.dat](results/reglu_gates/footprint.dat) (pgfplots columns), [footprint.pdf](results/reglu_gates/footprint.pdf).
- Why Python, not tern: it drives the lens's ctypes executor and `.npz` archives, and it hooks the Python tern
  interpreter to recover source lines.

```sh
uv run python -m tfs.reglu_lens provenance          # the sidecar (see reglu_lens.md)
uv run python -m tfs.reglu_gates                    # ~35 min, most of it the cut search
uv run python -m tfs.reglu_gates --cuts-from docs/results/reglu_gates/gates.json   # ~2 min, reuses the cuts
```

## 1. The causal footprint of one input token

The two runs differ in a single prompt token, at position 5. For each of the 313 microticks, both runs' full wire banks
are recomputed, and every gate whose value differs is counted:
- by kind: learned (reads trained weights), model (weight-free transformer arithmetic), compiled (runtime);
- by source op.

A difference is **live** if it reaches the next state within the tick. Live gates are found by a backward search from
the differing state outputs, through differing wires only. The other differing gates compute values that a mux then
discards: every block computes on every tick, and only the phase decides which result is kept.

| | gates | of all |
|---|---:|---:|
| ever differ (any tick) | 2,235,911 | **37.8 %** |
| ever differ by tick 78 (the root's choice) | 1,657,460 | 28.1 % |
| ever live | 1,546,833 | 26.2 % |
| learned gates that ever differ | 981,852 / 1,393,576 | 70.5 % |
| model gates that ever differ | 919,595 / 2,964,795 | 31.0 % |
| compiled gates that ever differ | 334,464 / 1,549,870 | 21.6 % |

How the difference spreads, tick by tick (gates differing / live; learned, model, compiled):

| tick | what | differ | live | live L / M / C |
|---:|---|---:|---:|---|
| 1–30 | before position 5 | 0 | 0 | the prompt register `p[5]` differs, and no gate reads it before then |
| 31 | begin of position 5: the clock writes `t[5]`, embedding | 1,493 | 1,011 | 338 / 0 / 673 |
| 32 | block 1 at the operand | 1,224,494 | 510,981 | 390,464 / 105,118 / 15,399 |
| 33 | block 2: the V entry that matters is written | 1,228,320 | 524,158 | 400,786 / 108,274 / 15,098 |
| 36 | finish of position 5 | 1,244,139 | 86,243 | 84,218 / 0 / 2,025 |
| 73–78 | position 12's forward; 78: logits of the child's operand | 0.33M–1.32M | 1.6k–566k | learned 0–403k |
| 98–126, 188–210 | a child region with identical tokens | 10k–38k | 3k–6k | **0 / 0 / all** |

Over the whole run, the input state differs only in:
- token memory `t`, `p`, `tlast`;
- the residual `x`, `xlast`, and the logits;
- the K/V caches: the operand position's entries from tick 32, every later position's from position 6 on;
- `ctx_token`, `ctx_tail`, `ctx_argmax`, `ctx_skill`.

The control registers (`regs`, `at`, `o`, `j`, `c`, `fault`, `pending` and the other `ctx_*`) never differ, even after
the root's output does: the two runs have the same control flow with different token values. 32 source components are
never touched, among them the controller's register read, the attention mask, the cache addressing, the weight
selection and the register muxes.

**What only the gate level shows: isolation, exactly.** While a child processes tokens that agree in both runs (ticks
98–126 and 188–210), **not one learned gate differs.** The child's attention mask (compiled) excludes the root's cache
entries, so the root's differing entries reach only:
- the score gates against those slots (model), whose results are masked out;
- the cache mux that carries the entries forward (compiled).

The only live differences are compiled gates carrying state. A head- or layer-level patching study can show that
patching the root's cache doesn't change the child. The gate count shows that nothing learned in the child computes
anything different, which is the stronger claim.

## 2. A minimal gate-level cut

Tick 33 is block 2 at the operand position. Its V cache entry (layer index 1, position 5) is the one entry whose
transplant flips the token ([reglu_lens.md §4](reglu_lens.md)). The search space is the static backward cone of that
entry's `VT`/`VS` state outputs, without the cache-write muxes themselves:
- 347,922 mid-tick gates;
- 182,349 of them differ between the runs: attn.norm 67,481, attn.qkv 99,128, kv.quant.V 15,740.

Overwriting a gate set with the other run's values at tick 33 and running to tick 78 is one test, ~1.5 s. ddmin
(Zeller's delta debugging) finds a set that is **1-minimal**: removing any single gate makes it fail, and this was
checked gate by gate. ddmin does not find global minima; the two scopes below give different sizes.

| direction | scope | gates | runs | written | VT / VS / KT elements changed vs unpatched |
|---|---|---:|---:|---|---|
| repair (corrupted → 12) | kv.quant.V output elements (1,013) | **14** | 253 | 12 | 14 / 0 / 0 |
| repair | whole V cone (182,349) | **6** | 100 | 12 | 75 / 4 / 7 |
| break (clean → not 12) | kv.quant.V output elements | **9** | 298 | 15 | 46 / 2 / 0 |
| break | whole V cone | 29 | 716 | 15 | 60 / 4 / 39 |

- **Repair with 14 gates.** These are 14 output elements of the quantizer's level computation (4 `sign`, 10 `mul`):
  head 0 dims 1, 2, 3, 6, 7, 10, 14, 15, 17, 22; head 1 dim 31; head 2 dims 8, 20, 27. With them, 14 of the 128 cached
  2-trit levels take their clean values, and the four scales keep their corrupted values. Then:
  - logit(12) = 924,697 against logit(4) = 509,833;
  - the root writes 12, and the whole rest of the run, all 313 ticks, equals the clean run token for token,
    including the published answer `label26`.
- **Repair with 6 gates.** These are 6 internal gates of the learned gain multiply in block 2's input norm (attn.norm,
  `norm/circuit:gain`, kind learned) at the operand position. Through the norm they reach Q, K and V: 75 levels and
  all 4 scales of the V entry change, and 7 key levels. The root writes 12, and the rest of the run again equals the
  clean run.
- **Break with 9 gates.** These are 9 pre-quantization V values (`add` elements of the level computation) in heads 0,
  1 and 2. Raising them raises two heads' scale (`max |v|`), so the 9 gates rewrite 46 cached levels and 2 scales.
  The clean run then writes 15 and publishes `label15`.

These are things only the gate level shows:
- The repair is not "restore the V vector". 14 of its 128 two-trit levels suffice, with the wrong scales left in place.
- The cheapest point is not in V at all: 6 gain products of the shared input norm.
- A rounding/maximum gate turns 9 gates into 46 cached values.

**Not provable.** A mid-tick wire patch runs a modified program: the STARK proves the shipped program, and an
overwritten gate is not an evaluation of it. These cuts are exact replays of a counterfactual program. State patches
at tick boundaries are runs of the shipped program from an edited state, and those are provable.

## 3. A compiled decision, read gate by gate

The decision: the child's copy of the root's operand token. At tick 127, the begin tick of position 21, token memory
`t[21]` is set to `t[13]`, the token the root wrote.

**Source lines.** The clock and controller are wire nets compiled from tern: `examples/wire/clock_net.tern` and
`region_net.tern`. `record_wires` reruns each program in the tern interpreter, with a hook on `wire._wire` that
records the tern call stack of every wire it allocates. Two facts make the labels apply:
- the rebuilt nets are byte-identical to the build products the shipped program was lowered from (checked);
- `toolnet.export` keeps circuit wire ids, and the lens provenance maps each final gate of a `reglu_level` node to its
  net wire.

Together these give every gate of the compiled nets its source line.

**The cone.** The static backward cone of `t[21]` within the tick has **2,852 gates, all compiled**. Its leaves are
state registers and constants only:

| leaf | count |
|---|---:|
| `t` | 160 |
| `p` | 160 |
| `logits` | 85 |
| `regs` | 4 |
| `pending` | 2 |
| `at`, `phase`, `budget`, `fault`, `prompt_length` | 1 each |
| constant cells | 320 |

So the decision reads no learned wire within the tick. A learned value reaches it only through a register: `t[13]`
was written by the clock from the logits register at tick 79.

**The path.** 20 gates carry the token, with value 27 (the token "4") in the corrupted run and 35 ("12") in the clean
one:

| clock_net.tern | gate(s) | value (corrupted) |
|---|---|---|
| 45 `push(mm,gate_by(c,tok_feat(g,"t{i}"),eqb(c,tok_feat(g,"source"),i)))` | the i = 13 copy gate | 27 |
| 48 `let copied=sum(c,mm)` | sum | 27 |
| 49 `let actor=choose(c,copy,copied,literal)` | 3 | 27 |
| 52 `let imposed=choose(c,forced,actor,pending_token)` | 3 | 27 |
| 53 `let selected=choose(c,in_prompt,prompt,choose(c,forced,imposed,ids[0]))` | 4 | 27, and `imposed − argmax` = 4 |
| 65 `let token=gate_by(c,selected,active)` | 1 | 27 |
| 79 `push(nt,choose(c,write,token,t{i}))` | 3 | 27 |
| recurrent_actor.py 92 `mux(s[t],dec[t],begin)` | 4 | 27 |

The flags gating the path, each with its value:

| flag | source | value |
|---|---|---:|
| `copy` | region_net.tern 89 (`mode ∈ {1,2}`) | 1 |
| `forced` | region_net.tern 92 | 1 |
| `forced` | clock_net 51 | 1 |
| `eqb(source, 13)` | clock_net 45 (`source` is the controller's cursor register) | 1 |
| `in_prompt` | clock_net 41 | 0 |
| `active` | clock_net 63 | 1 |
| `write` = `active ∧ at = 21` | clock_net 77 | 1 |
| `begin` | the phase net | 1 |

The clock also evaluates the argmax tournament over the logits register: 795 gates, clock_net 33–34. Its winner here
is token "0" (id 23), and the `forced` choice discards it: the 4 in the table is `imposed − argmax` = 27 − 23.

The learned decision before it, which token the root writes at position 13, has 87,684–566,316 live differing gates per
tick during position 12's forward (ticks 74–78). The compiled copy is 20 gates on a path, each with a line of source, reading only
registers.

## Scope

- One clean/corrupted pair, one seed, one operand slot. The footprint is the difference between two runs, not an
  attribution.
- The cuts are 1-minimal, not minimum: ddmin's result depends on the scope and the order. They were searched only at
  tick 33, in V's static cone, with values taken from the other run.
- The 6-gate norm cut also moves K and Q at the operand position, so it is in V's cone but not exclusive to V.
- The source lines cover the compiled nets: clock and controller. The other compiled gates (cache muxes, state muxes,
  the phase net) carry the `recurrent_actor.py` line of their tensor op.
