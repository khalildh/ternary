# In-circuit learning: the agent's training step as one uniform tick

Status: **design and sizing tooling, for review.** No learning run, no d128 build. The design keeps the recurrent ReGLU
agent ([paper](paper/reglu_ticks/main.tex): d128, four blocks, one shared block selected by a phase) one fixed function
applied every tick, and has that same function train the agent's weights, bit for bit as the integer trainer does.

The starting point is [reglu_selfimprove.md](https://github.com/khalildh/ternary/blob/reglu-selfimprove/docs/reglu_selfimprove.md)
(branch `reglu-selfimprove`). Its sizing found the agent's whole training step to be ≈ 14 G gates. The one gate-level
option that fit there was a tiled family of different programs (option E), which the user set aside, and Amendment 1
moved training to the native trainer. This document gives a different route: **one program per tick that does a
(token, layer) slice of every kind of work, with the model, the optimizer and the trainer's tape in addressed
memory.** A counter in the state selects addresses. Every tick runs every gate.

Code: `tfs/reglu_tick_ref.py` (the tensor reference: the schedule of ticks over the memory),
`tfs/reglu_tick.py` (the tick in gates, the executor's gather and scatter for the tests),
`scripts/research_reglu_incircuit/size_tick.py` (sizing), `scripts/research_reglu_incircuit/ref_agent.py`
(the reference against the Trainer at the agent's shape), `tests/test_reglu_tick.py`. Results:
`docs/results/reglu_incircuit/`.

## Summary

| | result | how known |
|---|---|---|
| the schedule of identical ticks reproduces `intref_hybrid.Trainer.step` | **exact**, every parameter and rule state after every step: the agent's shape from its checkpoint `step_06000` (t = 6001–6003, clipped, IGNORE targets, latent shift after block 2), the agent's shape from random weights (2 steps), 6 small shapes × 3 steps | measured (reference vs Trainer) |
| the gate tick equals the reference tick | **every write and every next register at every tick**, `dom` = 0, at three tiny shapes (F 2 and 8, KVQ 1 and 4, latent on/off, NL 2–3, H 2–4, 2–3 rule slots); disabled units raise no violation on the benign page | measured |
| no trainer variant needed | the trainer's cross-token reductions (lin_dw's batch scale, the clipping norm, attention's dK/dV) become extra sweeps of the same tick | measured (above) |
| gates per tick at d128 | **≈ 7.0 M** (S 0.07, F 0.80, H 0.56, B 1.95, DW 2.41, U 1.22) | **estimate** from 15 tiny shapes (D ≤ 32) |
| ticks per training step | 6,381 (forward+backward 2,721, weight gradients 2,560, rule 1,100) | exact (schedule) |
| gate evaluations per step | ≈ 45 G running every unit every tick; **≈ 15 G** if the executor skips disabled units | estimate |
| one step at 2.5 × 10⁸ gates/s | ≈ 3.0 min, or ≈ 1.0 min with skipping | estimate |
| memory | 7.76 M cells (950 k parameters and rule state; the rest tape, sums, buffer) | exact (layout) |
| builder | the ≈ 7 M-gate tick fits the current Python builder (≈ 2.5–3.5 GB, estimate) | estimate |
| F = 8 FFN backward | **fixed**: built and exact. The F ≤ 4 programs are byte-identical to main's | measured |
| clipping norm at d128 | **found**: the batched lowering's `sq_shift` overflows past 2¹⁴ entries per tensor (the agent's qkv has 49,152). The tick's split form builds and is exact | measured |

## The constraint, and how the design meets it

The circuit is one ReGLU program P, the same gates every tick. A tick computes `(S', W) = P(S, R)`:

- S is the register state: counters, addresses, enables and `dom`;
- R holds the blocks that the read ports gathered from memory at addresses taken from S;
- S' is the next registers;
- W holds the blocks the write ports scatter.

Each tick runs every unit, and each unit has fixed arithmetic:

| unit | per tick | analogue in the agent |
|---|---|---|
| S | the schedule (lr from t), every PRNG key of the step, the clip factor, and the decode of the next tick's tasks into registers | phase counter, clock |
| F | the forward of one token at one layer: norm, qkv, RoPE, K/V quantizer, attention over the window's keys, o, norm, xy, codes, pair, cube, latent shift. It writes the token's tape and its K/V row | microticks 1–4 (one block, layer selected) |
| H | the head of one token: final norm, logits, the masked loss's gradient, dh, the final norm's backward | microtick 5 |
| B | the backward of one token at one layer, top layer first and tokens in reverse. It adds its query's terms to the window's dK/dV sums and keeps each weight channel's running max and min of u = dY a | — |
| DW | the weight-gradient terms of one (token, layer) and the head's: q8 of u against the batch's scale, then G += q8 ⊗ X8 | — |
| U | the rule on 4 wide rows, 1 C row and 1 gain. Sweep 0 forms each row's gradient and adds its squares to per-tensor limb sums. Sweep 1 applies `srm` with the clip factor | — |

The registers only choose **which addresses** each unit reads and writes and whether its writes are kept, as the
agent's phase already chooses a layer's weights and K/V bank. There are no per-phase programs and no microcode. The
arithmetic depends on the registers in four places, and each one is data selection that the spec itself makes:

- at layer 0 the block input is the embedding;
- the latent shift is added at its layer;
- B's incoming gradient comes from H at the top layer;
- U's sweep bit decides which of its two output sets is written. Both are computed every tick.

A disabled unit reads the **benign page**: every port at its domain's value nearest 0. Its writes are dropped, and its
`assume` violations are multiplied by its enable before they reach `dom`. In the gate tests, disabled units on the
benign page raised no violation at all.

## 1. Addressed memory

**Regions.** Memory is a set of regions. Each region has a shape and a declared integer range (its dtype). Examples
are a matrix's int16 masters, its int8 copy W8, the raw gradient G, the tape region `xm` over (token, layer), the
dK sums of a layer, and the step's batch.

**Ports.** P declares a fixed list of ports. Each port is bound to one region and a fixed block shape: a row, a matrix,
or the window's T keys. A read port's address is a **register in S**, computed by the previous tick. The executor
gathers every read block before evaluating P, so P stays one combinational function of (S, R), and the address cone
never runs ahead of the gates. A write port's address can be a register or an output of the tick, because writes
happen after P. Each write port has an enable bit, which is an output of P.

**Ordering.** Reads see memory as it was at the start of the tick: every write of earlier ticks, none of the current
one. A unit that needs a value computed in the same tick takes it from a wire, not from memory: F selects its own
fresh key into the window's key block. A read-modify-write is a read port and a write port at the same address; the
read sees the old value.

**One writer per region.** Each region has at most one write port, so two writes in a tick can't conflict by
construction. Where two units would add into the same sum, the sum is split. U's clipping limb sums are kept per
(tensor, slot), and H and B write separate gradient buffers (`dxh`, `dxb`). The reference asserts that no cell is
written twice in a tick.

**Resets by address.** A sum or a running max starts over by reading the **zero page**, a register choice, with no
gates. That covers G at a step's first token, the dK/dV sums at a window's first query, the running extremes, the gain
sums and the limb sums. The embedding's scatter sums can't be reset this way, because the row a token touches is
data. U therefore writes zeros to each E row's sum in sweep 1, after reading it.

**Faults.** P clamps every address it computes and adds the fault bit to `dom`. The executor treats an out-of-range
address as a builder bug and stops. A written value outside its region's range is also a fault, and it counts into
the next tick's `dom`. The executor checks this on write; in a proof it would be the memory argument's range check. No
gates are spent on it.

The ranges are tight because the circuit is built with **lazy ports**: a port's domain is the interval of the wires
that write its region (`LazyCircuit`).

- Closed updates (running max and min) need nothing more.
- A sum of at most n terms per step (N tokens, or T queries) is declared with n × the term's bound.
- An int64 overflow can't happen on any in-domain input, so a disabled unit can read anything in its domain.

**Data-dependent addresses.** The E8 row of a token and the E-scatter row hold `tok[i]`. That needs a two-tick
pipeline: a port reads `tok[i]` at τ − 1 into an address register for τ. *Not built*: the tests' gather reads `tok`
directly.

**Mirroring it in the tensor reference.** `tfs/reglu_tick_ref.py` keeps the memory as numpy regions. Each unit reads
the memory as it is and returns writes, which land after all units have read; that is the same ordering. The test
gathers the gate tick's ports from the reference memory through the same addresses and compares every written block
and every next register at every tick. A lockstep run in Phase 2 would compare the write sets per tick and hash the
memory per step. At every step boundary, the parameter and rule regions must equal `Trainer.step`'s state, which is
the check the tests make.

**The per-tick STARK (design only; the user's decision is no proofs for the self-improve run).** wire_stark proves
"P maps root(S_t) to root(S_{t+1})" one tick at a time. With memory, the statement becomes "P maps (S_t, R_t) to
(S_{t+1}, W_t), and R_t, W_t are consistent with one memory". The proposal is offline memory checking:

- **The argument.** Blum et al.'s multiset construction, in the form zkVMs use (a grand-product or logUp argument).
  Every access contributes (region, address, timestamp, value) to a read multiset and a write multiset, and the proof
  shows init ∪ writes = reads ∪ final.
- **Wide words.** A port's block is one word: its value enters through a random linear fingerprint of the block's
  cells. That gives tens of tuples per tick, plus one field multiply-add per cell.
- **Timestamps.** Each word stores its last-write time, and t_prev < t is range-checked.
- **Region ranges.** Every written cell is range-checked against its region's range in the existing range table.

The challenges must come after all ticks' access logs are committed, so the proofs stop being independent per tick.
They become per-segment, for example one per training step, or two-phase: commit every tick, derive the challenges,
then prove each tick with them, recomputing the traces by the deterministic executor. Memory is committed once per
segment. The new pieces wire_stark needs are the access-log columns, the fingerprints, the permutation argument across
ticks and per-region range tables. *Not estimated*: the prover's cost per tick. The accesses are about 0.3–0.4 M cells
per tick against ≈ 7 M gate rows (an estimate).

## 2. The training tick

### The schedule (one step)

Here N = B·T = 640 tokens, NL = 4 and T = 40. τ is the tick within the step.

| ticks | F | H | B | DW | U |
|---|---|---|---|---|---|
| 0 … 2,720 (FB) | window w: tokens in order, layers 0..3 per token | token of the previous tick's F at layer 3 | window w − 1: tokens in reverse, layers 3..0 per token | — | — |
| 2,721 … 5,280 (DW) | — | — | — | token i, layer l (and the head's terms at l = 0) | — |
| 5,281 … 5,830 (U sweep 0) | — | — | — | — | rows' gradients, their squares into limb sums |
| 5,831 … 6,380 (U sweep 1) | — | — | — | — | srm per row with the clip factor; W8 and e for the next forward |

B lags F by one window (T·NL + 1 ticks), so a window's backward starts once its forward and its last head are done,
while F runs the next window. A U sweep takes max(⌈2,197 wide rows / 4⌉, 512 C rows / 1, 9 gains) = 550 ticks.

### Exactness: where per-token or slice-wise work could change the integers

| trainer step (`intref_hybrid`) | why a per-token tick could differ | what the schedule does | checked |
|---|---|---|---|
| `lin_dw`: per output channel, k = bitlen(max over N tokens of \|u\|) − 22 and M = max \|rshr(u, k)\|, before any error is quantized | needs all 640 tokens | B keeps each channel's running max pm and min nm of u. Since rshr is monotone, k = bitlen(max(pm, −nm)) − 22 and M = max(1, rshr(pm, k), −rshr(nm, k)). A second sweep (DW) quantizes u against them and adds q8 ⊗ X8 into the raw G | `test_dw_scale_from_running_extremes`, whole-step tests; a per-token scale fails them (`test_schedule_is_sensitive`) |
| `lin_dw`'s tail: G·M, the shift k + 20 − A − 24 with the 2⁵⁰ clip, rdivs 127, the int32 clip | only on the full sum | applied once per row in U | whole-step tests |
| causal attention backward: dK_j and dV_j sum over queries i ≥ j | a token's dk and dv need later tokens | B runs a window in reverse, so query i's terms dS_ij q_i and p_ij dh_i are added to raw sums in memory. Slot i is complete when token i is reached; rshr 12 / 15 and satc follow (the spec's `rshr_sum` identity) | whole-step tests |
| global clipping: S2 = Σ_tensors (ΣG²) ≫ 24 (gains ≫ 32), gmul = clip_of(S2, N) | needs every final gradient | U sweep 0 adds per-row limb sums (Σh², Σhl, Σl² of \|G\|'s 16-bit halves) per (tensor, slot). S computes S2 with Bm split at 2^(sh − 17) and then gmul. Sweep 1 uses that gmul | `test_s2_limbs_exact`, `test_s2_split_builds_at_agent_bounds` |
| srm per row: msq, the r2 fold (lag off), K/S, z, momentum with 3 hash bits, L = min((lr ≪ 24) // e, 2³¹ − 1), SR, row-scale doubling and halving | row-local, except c (one per tensor) and the hash index | c is double-buffered by step parity: every row of a tensor reads c[t mod 2] and writes c[(t + 1) mod 2], the same value. The hash index r·n + j is folded into the key, (key + r·n) mod 2³² | whole-step tests |
| error quantizers' PRNG (`iqerr8`, `lin_dw`): element index over the batch, i·out + j | per token, the index starts at 0 | the key is offset by i·out, mod 2³² | whole-step tests |
| gain gradients: Σ_t rshr(dy x̂, 16) | — | per-token rounding, then a sum in memory; satc in U | whole-step tests |
| E's gradient: satc(lin_dw(head) + rshr(Σ scatter of dx₀, 4)) | the scatter's rows are data | the raw scatter sum per row of E (`dE`) is folded in by U, which then zeroes the row | whole-step tests |
| the latent shift's clamp mask, applied to dx only at its layer | a uniform tick that computed the mask at every layer would zero gradients where the spec applies none (raw = ±(2³¹ − 1) at other layers) | the mask is selected to all ones off the latent layer | latent on/off shapes |
| the backward uses W8 and e before the update | — | U writes W8, P and e only after the B and DW sweeps | whole-step tests |
| the schedule's lr, the PRNG counters (CTR_STRIDE t + 2j + w) | — | computed every tick from t; t increments at the step's last tick | whole-step tests |

**Nothing needs a trainer variant.** The schedule equals `Trainer.step`, and so `hybrid_int_train`'s step (the spec the
self-improve doc pinned against the native trainer file by file):

| run | steps | result |
|---|---|---|
| the agent's shape (V 85, D 128, NL 4, H 4, F 8, KVQ 4, B 16, T 40, latent after block 2), from `step_06000` with its whole optimizer state, random tokens with 50% IGNORE and shifts | t = 6001, 6002, 6003 (gmul 11,930, 11,410, 9,892) | **equal** in every P, m, e, r2 and c |
| the agent's shape, random weights | t = 1, 2 (gmul 1,349, 1,285) | equal |
| 6 small shapes (KVQ 1 and 4, F 2–8, latent on/off, NL 2–4, H 2–4, kw 2–4) | 3 each | equal (gmul < 2¹⁶ in every run) |

The reference takes 11–15 s per agent step in numpy (`ref_agent.jsonl`).

Cheaper variants exist, but they would change the trainer, so they need pre-registration and are **not proposed**.
The previous step's lin_dw scale would fuse DW into B and save 2,560 ticks per step. The previous step's clip factor
would drop U's sweep 0 and save 550.

### The gate tick, checked

`tests/test_reglu_tick.py::test_gate_tick_lockstep` and the same driver at two more shapes compare the gate tick with
the reference at every tick. For each tick they gather every port from the reference memory and run the one program.
Every block the reference writes equals the program's output, every next register equals the reference decode of τ + 1,
`dom` = 0, and no unit's violation counter is nonzero, enabled or not. The step's end state equals the Trainer's.

| V, D, NL, H, F, KVQ, B, T; latent; wide/C slots | gates | ticks per step × 2 steps | mismatching ticks |
|---|---:|---:|---:|
| 5, 8, 2, 2, 2, 4, 2, 3; 0; 2/1 | 466,686 | 109 × 2 | 0 |
| 6, 8, 3, 4, 2, 1, 2, 4; none; 3/2 | 551,949 | 137 × 2 | 0 |
| 5, 8, 2, 2, 8, 4, 2, 3; 1; 2/1 | 719,900 | 109 × 2 | 0 |

The units reuse the hybrid lowering's parts (`reglu_hybrid_parts`, `reglu_block_parts`) at one row. New here: `rope1`,
`levels` (KVQ > 1 in gates, which the batched lowering did not have), `attend1` and `attn_bwd1` (one query against a
window of keys with a position mask), `dw_site`, `grad_tail`, `sq_limbs`, `s2_of`, `key_off` and `decode_gates`. Three
shared ops gained an opt-in `key=` argument (a PRNG key given as a wire). Their defaults leave every existing program
unchanged: the hybrid step is 998,990 gates with program hash `86aa3f57…` on main and on this branch, and the ffn parts
F 2 and F 4 and lin are equal too.

## 3. The task generator, the labeler and the buffer in the circuit

This part is design only; none of it is lowered yet. A unit Z joins the tick (the self-improve loop's Fuzzer v1,
`Labeler` and `write_buffer`):

- **Fuzzer.** Step s draws j = lowbias32((j + prng_key(F, s + 1)) mod 2³²), with 8 draws per step: the same `L.key` /
  `L.hash` gates as the error quantizers, about 2 k gates per draw. Z makes one draw per tick on 8 ticks. A repair
  slot's table index is draw mod 1,152 (a constant division). The 1,152 actor-local conversations (case, depth), in
  `build_rows`'s order, are a ROM region.
- **Labeler.** A conversation's two rows (inline and token mode) are the teacher's templates: at most family × depth ×
  mode = 24 token templates of 41 entries, in ROM. Each entry is a constant, an operand, the child's answer or PAD,
  plus a learned bit. The answer comes from the agent's **compiled addition skill** (`actor_mid_add_net`), evaluated
  in gates on the leaf's visible question. If inference and training share one function, these are the same skill
  gates. The label token is codebook[book, s] (a 2 × 31 ROM) or NUM + s. The latent shift is the skill's one-hot
  through the frozen 31 × 128 projection, stored as an index; F reads the projection row by address. Targets are the
  next token where learned, IGNORE elsewhere.
- **Buffer.** Two copies by step parity. Z writes step k + 1's 16 rows (640 positions, one per tick) during step k's
  DW and U sweeps, which last 3,660 ticks. Leaf slots 0–1 and corpus slots 6–7 are ROM tables (SHA-256 pinned) that Z
  copies by address.
- **Checks** (as Amendment 2 did for the Python labeler): every one of the 1,152 × 2 rows against `Labeler.rows` /
  `build_rows`, and the draws against `fuzz_draws`.

*Not known*: the skill circuit's gate count inside Z.

## 4. Known blockers

- **The builder.** The Python builder needs 420 B per gate on 1–5.6 M-gate builds (the self-improve doc). On the
  tick's tiny builds it measured ≈ 0.3 KB per gate above a ≈ 0.25 GB base (0.5 GB at 0.47 M gates, 0.81 GB at
  1.47 M).
  - **The ≈ 7 M-gate d128 tick fits** in one process here, at ≈ 2.5–3.5 GB (estimate). The d128 sizing and a first
    build need no new builder.
  - It would not fit a tick with more work: all four layers per tick is ≈ 4× (≈ 25–30 M gates) and a larger model is
    more.
  - **The leaner builder** (proposed, in tern per CLAUDE.md) would be a std module mirroring `Lo`'s ops, with one
    interval per wire array, constant folding, and the forms streamed to disk in the packed executor's format.
    Dead-code elimination would be a reverse pass over the stream with a bitset. The target is ≈ 25–40 B per gate.
  - The units would be ported one at a time. Each must give a byte-identical program hash against the Python lowering
    at tiny shapes, as ternc is checked against `compiler.py`.
- **`l2_bwd` at F = 8 (fixed here).** The interval of xh·mu was 2^62.99: |s| ≤ F 2²⁸ 2²⁴ and the shift 28 − k can be
  21.
  - The fix is `xh_mu`: rshr(xh mu, 28) on mu's 12-bit split, ⌊(xh mh + ⌊(xh ml + 2²⁷) / 2¹²⌋) / 2¹⁶⌋. It is taken only
    where the plain product's interval fails, so the F ≤ 4 programs are unchanged (hashes above).
  - The FFN part at F = 8 builds (531,273 gates at N 2, D 8) and equals the spec on 56 random cases.
- **The clipping norm at d128 (found here).** `reglu_hybrid_parts.sq_shift` forms Bm·2¹⁷ over a whole tensor, which
  passes the 2⁶² bound beyond 2¹⁴ entries: (384, 128) raises, (64, 128) builds. So the batched step's lowering could
  not build at the agent's shape either. The tick sums limbs per row and splits Bm (`s2_of`).
- **Unknown at d128:** every other interval at N = 640 and T = 40, for example the softmax sum's assume (T 2³⁰) and the
  sums declared as n × the term's bound. The d128 build is what finds them.

## 5. Sizing

`size_tick.py V D NL H F KVQ B T --kw K --kc K --latent L` builds the whole tick as one program. It prints one JSON line:

- gates by unit, wires, edges, build seconds and peak memory;
- the ports' cells read and written per tick;
- the schedule (ticks per phase, ticks each unit is enabled);
- gate evaluations per step (every unit every tick, and skipping disabled units);
- the memory's cells, and one C-executor tick on the benign page.

`--fit` fits each unit to terms from its construction over the measured shapes and extrapolates to the agent. The
per-multiply-accumulate costs are held at their `--micro` values (one lin, lin_dx and dw_site at four sizes: 3.31,
3.00 and 4.00 gates per MAC), because at D ≤ 32 the per-output terms swamp the D² terms. `--plan` prints only the
schedule and memory.

Measured at 15 tiny shapes (`sizing_tiny.jsonl`; builds 13–21 s, 0.48–0.81 GB):

| V, D, NL, H, F, KVQ, B, T (wide slots) | gates | S | F | H | B | DW | U |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5, 8, 2, 2, 2, 4, 2, 3 (2) | 466,689 | 38,081 | 38,675 | 35,498 | 122,167 | 134,245 | 98,023 |
| 5, 16, 2, 2, 2, 4, 2, 3 (2) | 785,655 | 38,086 | 66,106 | 53,031 | 216,661 | 250,443 | 161,328 |
| 5, 24, 2, 2, 2, 4, 2, 3 (2) | 1,107,433 | 38,101 | 94,778 | 70,425 | 312,518 | 367,171 | 224,440 |
| 12, 32, 2, 2, 2, 4, 2, 3 (2) | 1,471,933 | 38,106 | 125,326 | 107,187 | 409,855 | 503,790 | 287,669 |
| 5, 8, 2, 2, 8, 4, 2, 3 (2) | 719,900 | 38,081 | 45,197 | 35,498 | 173,621 | 168,913 | 258,590 |
| 5, 16, 2, 4, 4, 4, 2, 5 (3) | 926,609 | 38,123 | 84,003 | 53,031 | 240,752 | 263,175 | 247,525 |

The fits (in-sample max error ≤ 1.9%, leave-one-out ≤ 4.4%) and their extrapolation to the agent's shape with 4 wide
slots are below. **This is an estimate**: D is extrapolated 4×, T 7× and N 100× beyond the fitted shapes, and N moves
the declared sum ranges and so some decomposition widths.

| unit | per tick at d128 (estimate) | ticks enabled per step | evaluations per step |
|---|---:|---:|---:|
| S | 0.07 M | 6,381 | 0.45 G |
| F | 0.80 M | 2,560 | 2.05 G |
| H | 0.56 M | 640 | 0.36 G |
| B | 1.95 M | 2,560 | 4.99 G |
| DW | 2.41 M | 2,560 | 6.17 G |
| U (4 + 1 + 1 slots) | 1.22 M | 1,100 | 1.34 G |
| **tick** | **≈ 7.0 M** | 6,381 | **44.7 G every unit; 15.4 G skipping** |

The 15.4 G is close to the batched step's ≈ 14 G (reglu_selfimprove.md), as it should be: the tick does the same work
in slices. Running every unit every tick costs 2.9× that. Two things would close the gap. An executor can skip a
disabled unit, which leaves the program unchanged; the tests check that disabled units cannot change the state or
`dom`. Alternatively, up to three trajectories (the judge's candidate and its two replicates, or the three seeds) could
interleave their phases in one memory, so that every unit is busy; that would be a schedule change, not a program
change.

At the executor's measured 2.5 × 10⁸ gates/s, a step is ≈ 3.0 min, or ≈ 1.0 min with skipping. The pre-registered
200-step trajectory would be ≈ 10 h, or ≈ 3.4 h with skipping. A seed with its replicates (≤ 600 steps) would be
≈ 30 h, or ≈ 10 h (estimates).

**The d128 sizing (to run after the self-improve seeds finish; one heavy job, ≈ 2.5–3.5 GB expected):**

```sh
TERN_NO_GPU=1 TERN_THREADS=2 PYTHONPATH=. nice uv run python scripts/research_reglu_incircuit/size_tick.py \
  85 128 4 4 8 4 16 40 --kw 4 --kc 1 --latent 1 >> docs/results/reglu_incircuit/sizing_agent.jsonl
```

## Open questions and what is not known

1. **d128 numbers.** The tick's gates, build memory, executor time per tick and port cells per tick are estimates until
   the command above runs. Intervals at N = 640 and T = 40 may still pass 2⁶² somewhere (see §4).
2. **The executor.** A C executor with regions, gather and scatter by address registers, write enables, range checks
   on write and optional skipping is not written. The tests' gather is Python over the reference memory.
3. **The address pipeline** for `tok`-dependent rows, and gates that compute every port's address from the task
   registers: not built. `decode_gates` produces the task registers and enables, checked at every tick.
4. **Z** (fuzzer, labeler, buffer in gates): designed above, not lowered.
5. **One function with inference.** F is one block's forward for one token with K/V read from memory, which is what
   the agent's microticks 1–4 do. The natural end state is one program: the agent's microtick (controller, argmax,
   actors, skill) plus the training units, with a mode register. Its weights would live in memory, replacing both the
   `w_*` state ports of `reglu_selfimprove_infer.py` and the agent's per-layer weight and K/V multiplexers, which are
   16 LND gates of the agent's cache alone. To check: the decode forward's integers against `Trainer.forward` under
   the agent's actor masks, which differ from the training windows' causal mask. Not designed in detail.
6. **Long runs.** The reference was compared over 2–3 steps at the agent's shape and the gate tick over 2 steps at tiny
   shapes. Long-run domains (gains |g| ≤ 16, row scales < 2²⁹, the declared sum ranges) are counted in `dom` but not
   yet exercised.
7. **The learning-rate schedule.** The tick computes the Trainer's `sched(t − 1, steps, warmup)`. The self-improve
   driver passes its own per-segment cosine (`lr_at`), which in gates is the same `sched` on t − t₀. Not checked.
8. **The STARK memory argument:** design only (§1). The prover's cost and wire_stark's changes are not estimated
   beyond the access counts.

## Reproduce

```sh
export TERN_NO_GPU=1 TERN_THREADS=2 PYTHONPATH=.
uv run pytest -q -n 2 tests/test_reglu_tick.py                               # schedule = Trainer, gate tick = reference
uv run python scripts/research_reglu_incircuit/ref_agent.py --steps 2         # the agent's shape, random weights
uv run python scripts/research_reglu_incircuit/ref_agent.py --steps 3 --ckpt AGENT_STEP_06000_DIR
for s in "5 8 2 2 2 4 2 3 --kw 2" "5 16 2 2 2 4 2 3 --kw 2" ...; do                # sizing_tiny.jsonl's shapes
  nice uv run python scripts/research_reglu_incircuit/size_tick.py ${=s}; done
uv run python scripts/research_reglu_incircuit/size_tick.py --micro
uv run python scripts/research_reglu_incircuit/size_tick.py --fit docs/results/reglu_incircuit/sizing_tiny.jsonl
uv run python scripts/research_reglu_incircuit/size_tick.py --plan --kw 4        # schedule and memory at the agent
```
