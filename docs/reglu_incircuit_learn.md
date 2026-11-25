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
| the gate tick equals the reference tick | **every write and every next register at every tick**, `dom` = 0, at three tiny shapes (F 2 and 8, KVQ 1 and 4, latent on/off, NL 2–3, H 2–4, 2–3 rule slots); disabled units raise no violation on the benign page; **and at the agent's shape: all 6,381 ticks of one step from `step_06000`**, with the step's end state equal to the Trainer's | measured |
| no trainer variant needed | the trainer's cross-token reductions (lin_dw's batch scale, the clipping norm, attention's dK/dV) become extra sweeps of the same tick | measured (above) |
| gates per tick at d128 | **7,905,125** (S 0.07 M, F 0.86, H 0.57, B 1.95, DW 2.42, U 2.04); the fits' estimate was 7.0 M (U was 1.22 M) | measured (built: 13.7 s, 2.8 GB peak) |
| ticks per training step | 6,381 (forward+backward 2,721, weight gradients 2,560, rule 1,100) | exact (schedule) |
| gate evaluations per step | 50.4 G running every unit every tick; **16.4 G** if the executor skips disabled units | measured gates × schedule |
| one step | **3.5 min** measured (6,381 C-executor ticks of 32.7 ms); ≈ 1.1 min with skipping (estimate) | measured / estimate |
| memory | 7.76 M cells (950 k parameters and rule state; the rest tape, sums, buffer) | exact (layout) |
| the executor on threads | **bit-identical** to one thread at every tick of the d128 Z-fed step (and the ledger's hash); one step with skipping 65.9 s → 51.0 s at 4 threads (1.29×), answering 19.6 → 15.6 ms per token ([Threads](#threads)) | measured |
| builder | the 7.9 M-gate tick builds with the current Python builder in 14 s at 2.8 GB peak | measured |
| intervals at d128 | the first d128 build refused (a one-hot pick bounded at T × a row: 2^65.3); fixed with the other site an interval-only pass found (`size_tick.py --dry`, 10 s); the pass is now clean | measured |
| F = 8 FFN backward | **fixed**: built and exact. The F ≤ 4 programs are byte-identical to main's | measured |
| one program for the agent and its training | **built** ([Answer mode](#answer-mode-the-unified-program-built)): 7,975,998 gates. 1,007 conversations match the shipped agent at every microtick (424 / 424 in-range, 0 / 60 sealed, in both delivery modes, now one register). Training in it equals `Trainer.step` with skipping on and off. A combined answer, train, adopt, answer run passes | measured |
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
- **Intervals at d128 (found and fixed).** The first d128 build refused in `pick_row`. Its one-hot pick of the dK sum
  was bounded at T × a row (2^65.3), though a one-hot selects one row.
  - `pick_row` and `select_oh` now give the sum one value's interval. `onehot_list`'s bits [x = j] have at most one
    set for any x, by construction.
  - `pick_row(checked=True)` serves bits that are not built that way: it takes the pick only where they sum to 1, else
    0 plus a violation in `dom` (`test_pick_row`).
  - An interval-only pass (`dry_run`, `size_tick.py --dry`) runs the tick's function with no gate forms kept. It
    records every interval past the bound with its site, clamping it instead of raising. It takes 10 s at d128 and
    found one more site: `shr_v` on u = dY a (2^61.3 for o's errors) built a 63-bit restoring division whose top trial
    divisor passes 2^62.
  - `shr_v` now takes its existing magnitude path whenever the trial divisors would not fit. That changes only
    programs that raised before: main's hybrid and block steps and their parts keep their hashes.
  - The pass is now clean (`test_d128_intervals`), and the build succeeded.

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

The fits (in-sample max error ≤ 1.9%, leave-one-out ≤ 4.4%) were extrapolated to the agent's shape with 4 wide slots
before it was built (D 4×, T 7× and N 100× beyond the fitted shapes). The d128 tick was then built
(`sizing_agent.jsonl`):

| unit | estimate | **measured at d128** | ticks enabled per step | evaluations per step |
|---|---:|---:|---:|---:|
| S | 0.07 M | 70,515 | 6,381 | 0.45 G |
| F | 0.80 M | 857,257 | 2,560 | 2.19 G |
| H | 0.56 M | 566,226 | 640 | 0.36 G |
| B | 1.95 M | 1,952,471 | 2,560 | 5.00 G |
| DW | 2.41 M | 2,417,083 | 2,560 | 6.19 G |
| U (4 + 1 + 1 slots) | 1.22 M | **2,041,573** | 1,100 | 2.25 G |
| **tick** | 7.0 M | **7,905,125** (+12.8%) | 6,381 | **50.4 G every unit; 16.4 G skipping** |

Every unit came within 7% of its estimate except U, which is 67% over: its rows' declared sums grow with N, and the fits
had N ≤ 10. The build took 13.7 s and peaked at 2.8 GB. The program has 8.20 M wires and 25.5 M edges; it reads 291 k
and writes 105 k port cells per tick. One C-executor tick on the benign page took 31.4 ms. The whole tick was then run
in lockstep with the reference for one full step from `step_06000` (`lockstep_agent.py`, `lockstep_agent.json`), and
**every one of the 6,381 ticks** matched: every write, every next register, `dom` = 0, and the step's end state equal
to `Trainer.step`. The program ran 208.5 s of the step, 32.7 ms per tick. That lockstep build has 7,901,615 gates
rather than 7,905,125, because its schedule and seed constants differ from the sizing run's defaults.

The 16.4 G is close to the batched step's ≈ 14 G (reglu_selfimprove.md), as it should be: the tick does the same work
in slices. Running every unit every tick costs 3.1× that. Two things would close the gap. An executor can skip a
disabled unit, which leaves the program unchanged; the tests check that disabled units cannot change the state or
`dom`. Alternatively, up to three trajectories (the judge's candidate and its two replicates, or the three seeds) could
interleave their phases in one memory, so that every unit is busy; that would be a schedule change, not a program
change.

A step measured 3.5 min of executor time (2.4 × 10⁸ gates/s), or ≈ 1.1 min with skipping (an estimate). The
pre-registered 200-step trajectory would be ≈ 11.6 h, or ≈ 3.8 h with skipping. A seed with its replicates (≤ 600 steps)
would be ≈ 35 h, or ≈ 11 h.

**The d128 sizing** (one heavy job; before building, `--dry` checks every interval at the shape in seconds):

```sh
TERN_NO_GPU=1 TERN_THREADS=2 PYTHONPATH=. nice uv run python scripts/research_reglu_incircuit/size_tick.py \
  85 128 4 4 8 4 16 40 --kw 4 --kc 1 --latent 1 --dry
TERN_NO_GPU=1 TERN_THREADS=2 PYTHONPATH=. nice uv run python scripts/research_reglu_incircuit/size_tick.py \
  85 128 4 4 8 4 16 40 --kw 4 --kc 1 --latent 1 >> docs/results/reglu_incircuit/sizing_agent.jsonl
TERN_NO_GPU=1 TERN_THREADS=2 PYTHONPATH=. nice uv run python scripts/research_reglu_incircuit/lockstep_agent.py \
  --steps 1 --ckpt AGENT_STEP_06000_DIR
```

## The executor with addressed memory

Status: **built and exact.** The executor is `tfs/reglu_mem.c`, run through `tfs/reglu_mem.py`. The layout and
bindings are `tfs/reglu_mem_layout.py`, and the tests are `tests/test_reglu_tick.py`. The function is the same every
tick, and the memory is part of the state.

**Semantics as built.**

- **State.** The state is a register file plus a flat int64 memory of regions.
- **Versions.** The parameters and their rule state are held in 5 versions: 0 and 1 are the live double buffer,
  2 the candidate, 3 and 4 the replicates. Training reads and writes version `traj`, a register whose domain is 2–4.
  The tensors of one kind share a region: wide rows, C rows, gains.
- **Registers come from the previous tick.** The tick's S unit computes, for the next tick:
  - every port's cell offset, `addr.<port>` and `waddr.<port>`, as an affine form of the decoded task registers;
  - every zero-page bit, `zp.<port>`.

  For the current tick it computes every write enable, `wen.<port>`.
- **No data-dependent addresses.** The token's embedding row and the embedding scatter are taken through the token's
  one-hot over whole-table reads.
- **Reads see the memory as it was at the start of the tick.** For each input port the executor supplies one of:
  - its register;
  - `len` cells of its region at its address;
  - zeros, when its zero-page bit is 1;
  - the benign values (each port's domain value nearest 0), when its unit is disabled.
- **Writes land after every read**, for each write port whose enable is 1.
- **Next state.** The next registers are the program's register outputs.
- **Faults count into `dom` and never wrap:**
  - a read or write outside its region: the read gets the benign values, the write is dropped;
  - a write into a protected range (the live versions 0 and 1, the RoPE ROM, the judge's region): dropped;
  - a written cell outside its region's range: the block is dropped. A region's range is the hull of the domains of
    the ports that read it;
  - two enabled writes overlapping in one region in one tick: the later one is dropped. With the shared regions, "one
    writer per region" became "disjoint writes per region", checked every tick;
  - a read cell outside its port's domain: the port gets the benign values.
- **Errors that stop the tick** (the tick returns a code): a register outside its domain at the start of a tick, an
  int64 overflow in a gate, or a write enable that is not a bit.
- **The mode.** A `mode` register makes a tick idle (τ held at 0, every unit disabled) or training. The judge's
  request lives in its protected region, which the program only reads. It takes effect at a step boundary only, the
  default the design proposed; co-scheduling is not built (`Layout(mode_switch=)`). A run starts with one idle tick,
  which computes the first training tick's registers.
- **Owner blocks.** The default is 40 slots with a fault beyond (`Layout(owner_slots=40, owners=16)`). It is recorded
  but not allocated: answer mode is not built yet.
- **Skipping (an executor option).** With `skip = 1` a disabled unit's gates are not evaluated, and the wires it
  exports are 0. The program is unchanged. When loading, the executor checks that each skippable unit (F, H, B, DW,
  U) is one contiguous range of gates, and that it reads only inputs, constants, the S unit's wires and its own
  wires. So skipping one unit cannot change another's values, and its `dom` term is multiplied by its zero enable.

**Results.**

| check | result |
|---|---|
| tiny shapes: (5, 8, 2, 2, 2, 4, 2, 3), (5, 8, 2, 2, 8, 4, 2, 3), (6, 8, 3, 4, 2, 1, 2, 4) with 3 + 2 slots; two steps each, one executor skipping and one not | at every tick every memory region equals the reference, the registers equal the reference decode, `dom` = 0, no fault, and the two executors' registers and memory are bit-identical; the end states equal `Trainer.step` |
| faults | an out-of-region read and write (only the dropped block differs from a good tick); a write aimed at live version 0 (refused, the live copy unchanged); written values outside the range; overlapping writes; a register outside its domain (the tick stops) |
| the mode | a request to stop, made mid-step, takes effect at the step's end; then τ stays 0, every unit is disabled, and t holds |
| **the agent's shape, one step from `step_06000`** (`lockstep_agent.py`, `docs/results/reglu_incircuit/executor_agent.json`) | **all 6,381 ticks**: the skipping and non-skipping executors bit-identical, registers equal to the decode, `dom` = 0, no fault, every region the reference wrote equal; at the end every region equals the reference and the reference equals `Trainer.step` |
| program | 7,936,431 gates. It grew by 31 k for the address registers, the one-hot picks and the mode |
| **time per step** (C executor, one thread) | **188.7 s** evaluating every gate (the Python-gathered run took 208.5 s); **63.0 s** skipping disabled units (estimate was ≈ 66–70 s). A 200-step trajectory is ≈ 3.5 h with skipping |
| memory | peak 3.3 GB for the build plus two executors and the reference |

### Threads

Status: **built and exact; modest speedups.** `MemExec(threads=N)` (at most 4; `threads=1` is the executor above,
unchanged) runs the program's gates on N threads. Reads, writes, faults and `dom` stay on the calling thread, as do the
ports. Only gate evaluation is split.

**How.** At load the executor:

1. cuts the program into segments: each skippable unit's range, and the S ranges between them;
2. gives every gate a dependency level, 1 + the largest level among the gates it reads;
3. sorts each segment's gates by level, keeping program order within a level;
4. packs the gate arrays in that order, with wire indices as int32;
5. renumbers the wires so that each level's outputs are contiguous. The renumbering is the threaded context's own
   view; ports, exports and constants are remapped.

Per tick, a level of at least `min_width` gates (default 1024) is split into chunks that threads take from an atomic
ticket. A narrower level runs on the calling thread, so the long thin chains pay no barrier. Idle workers wait on the
ticket with WFE for about 2 ms, then sleep. Skipping is unchanged: a skipped unit's segment is not run.

**Why it is exact.**

- Every gate is computed once, with the same checked arithmetic. A gate's inputs come from earlier levels, so values
  do not depend on the schedule.
- The reported overflow is the single-threaded one: the first overflowing gate in program order.
  - When a level overflows, the rest of its segment evaluates only gates with a smaller index than the smallest
    overflow found so far. Those gates cannot depend on it.
  - The smallest index wins, and its code and index are reported (`err_op()`).
  - After an error, wires past the failing gate are unspecified, as in any stopped tick.
- `dom` and the fault counts are computed by the calling thread, so they are the same for any thread count.

**A race, found and fixed.** In the first ticket version, a worker could read the next level's chunk count while the
ticket was still exhausted, and take a phantom chunk. At d128 this showed up as spurious overflow errors, never as
silently different state. The chunk count now lives in the ticket. The tiny test now splits every level into one-op
chunks: with the bug reintroduced it failed in one of two runs.

**Tests** (`tests/test_reglu_tick.py`):

| test | what it covers |
|---|---|
| `test_threads_bit_identical` | 1, 2 and 4 threads; widths 8 and 1 (every level split); skipping on and off. Every tick of a tiny step is bit-identical across all of them: registers, the whole memory, the faults |
| `test_executor_faults[4]` | the fault tests at 4 threads |
| `test_threads_faults_and_overflow` | the fault counts and memory; an int64 overflow (weights set to 2⁴⁰) giving the same code and gate at 1 thread, 4 threads, and 4 threads with one-op chunks |

**At the agent's shape** (the unified program with Z, 7,992,703 gates; `docs/results/reglu_incircuit/threads_*.jsonl`):

- **Exactness.** In the Z-fed step from `step_06000` (`unified_run.py zstep --configs 4:0,4:1`), three executors ran
  side by side: 1 thread without skipping, 4 threads without skipping, and 4 threads with skipping. They were
  bit-identical at every tick of the fill and of all 6,381 training ticks. The state hash equals the ledger's step-1
  hash `daa3d670…`. Every timed run below also ends on that hash.
- **Per training step** (`ztime`, one executor; load average about 7–8 from other sessions' jobs on a 14-core M4 Pro;
  `nice`). The first 1-thread skipping run overlapped my tests and was rerun:

| threads | with skipping | without skipping |
|---|---|---|
| 1 | 65.9 s | 193.9 s |
| 2 | 55.2 s (1.19×) | 156.3 s (1.24×) |
| 4 | **51.0 s (1.29×)** | **153.3 s (1.26×)** |

- **Per answered token**, with skipping (13 recorded conversations, both delivery modes, lockstep with the shipped agent
  at every microtick): **19.6 ms at 1 thread, 15.6 ms at 4** (1.26×).
- **Level widths per unit** (`level_profile.py --z`). A tick has 18,921 levels. Gates in levels at least 1,024 wide make
  up 62% of the program, and 94% at 256:

| unit | gates | levels | widest | levels ≥ 1024 (their share of gates) | levels ≥ 256 (share) |
|---|---|---|---|---|---|
| S | 116,873 | 1,296 | 8,566 | 14 (30%) | 32 (38%) |
| F | 868,941 | 3,847 | 98,305 | 22 (35%) | 1,313 (90%) |
| H | 566,226 | 3,193 | 21,761 | 8 (14%) | 1,023 (73%) |
| B | 1,974,691 | 7,356 | 98,304 | 282 (34%) | 3,226 (90%) |
| DW | 2,417,083 | 676 | 197,075 | 438 (93%) | 663 (100%) |
| U | 2,037,976 | 2,495 | 71,000 | 970 (81%) | 1,461 (99%) |
| Z | 10,897 | 42 | 4,090 | 3 (70%) | 5 (89%) |

**Why the gain is small.**

- **Gates are cheap.** A gate costs about 4 ns on one thread, so a 1,024-gate level is only about 4 µs of work. A
  handoff between cores costs about as much.
- **Overhead in the wide levels.** From the 2- and 4-thread timings (as wide time ≈ W / T + overhead), about 30 s of
  the wide levels' time at width 512 is per-level overhead.
- **Very wide thresholds are slower.** At widths 4,096 and 16,384 a step takes 85–92 s. The narrow levels then hold
  most of the gates, and they ran slower than the same gates on one thread alone. A likely reason is that values just
  written by other cores' caches miss on the calling thread; this is not measured.
- **Level order itself is a win.** Level order on one thread (packed and renumbered) is *faster* than program order:
  62 s against 66–74 s per step with skipping. Before the renumbering it was 1.6× slower.
- **The machine was not quiet** (other sessions' jobs). Spinning or WFE-waiting workers are sensitive to that, so the
  speedups may be larger on an idle machine; this was not measured.

## Answer mode: the unified program, built

Status: **built and exact.** The code is `tfs/reglu_agent.py`, with answer mode in `tfs/reglu_tick.py` and its
layout in `tfs/reglu_mem_layout.py`. The harness and replay are `tfs/reglu_unified.py` and
`scripts/research_reglu_incircuit/unified_run.py`; the combined run is `tfs/reglu_unified_combined.py`. The paper's
agent and its trainer are now **one** program at the agent's shape, the same gates every tick. A mode register
(idle / train / answer) picks each tick's work.

**What is in the one program.**

- **The agent's control.** This is compile_graph's state machine without the transformer block: the actor
  controller, the clock's decision (argmax, forced copies, the token / owner / position / copy memories, the mask), the
  six-phase microtick machine, and the skill with its result port and projection.
  - The four compiled nets are imported gate for gate from their exported levels (19,091 + 2,085 + 360 × 2 + 280 + 208
    gates).
  - The glue between them (packs, takes, muxes, the projection, the fault maximum) is written as compile_graph writes
    it, op for op.
  - It runs in the S unit every tick and holds its state when not answering.
- **The imported nets carry no intervals.** Interval arithmetic cannot see that their eq tests' outputs are bits, and
  their bounds explode within a few levels. Their arithmetic is checked int64 at run time, as in the shipped program,
  and every output is held to its domain by an `assume` counted in `dom`. Bits are held to [0, 1], so the glue's
  selects are compile_graph's muxes exactly. `dom` stayed 0 in every run below.
- **The transformer block is the training F unit.** On a block microtick, F runs at the actor's row N + owner·T +
  local. Its key block is (layer, owner) and its mask is [slot ≤ local].
  - The token comes from the agent's latch.
  - The skill's shift is written to the shift row on the block-0 microtick and added after block CUT.
  - The weights are read from the conversation's pinned live version (`wver`).
- **The logits are the H unit's forward on the finish microtick,** written to memory.
- **The delivery mode** (inline, token, zero), three programs in the shipped artifacts, is one register (`dmode`).
- **Defaults** (configurable in `Layout`): 16 owner blocks of 40 slots, with a fault when an actor goes past either;
  mode switches at step and token boundaries only.
- **Gates.** The program is **7,975,998 gates**, against an estimate of ≈ 8.0 M: the training units' 7,936,431 plus
  ≈ 40 k for the agent's control. The build takes 14.6 s, and the interval-only pass is clean.

**Forbidden attention is zero by construction, and that is checked.** At every block microtick the harness asserts
that the forward's key-block address register equals the actor's own block, (layer · N_total + N + owner · T) · D, and
that its row and position are the actor's. The keys of any other actor are therefore never read. The shipped program's
probabilities on every key outside the actor are 0, and the unified program's beyond the query's slot are 0; both are
compared at every block microtick.

**The replay against the shipped agent.** "The same" is defined under the layout map in `tfs/reglu_unified.py`. At
every microtick, every agent state value both programs hold must be equal, and so must the logits. On block
microticks the block residual, the K/V row written (levels × unit) and the attention probabilities over the actor's
own keys must be equal too, and on finish microticks xlast. It follows that the tokens, owners, positions, forced
flags, the registers at every commit, the skill events, the public answer, halt, fault and the microticks to halt are
all equal. Each conversation is compared against the shipped program of its delivery mode (`inline.npz`, `token.npz`,
`zero.npz`, SHA-256 checked).

The paper's agent is `step_06000` in live slot 0. Every row below ran in lockstep at every microtick, with `dom` = 0, no
executor fault, and the forward always on the actor's own key block.

| conversations | modes | microticks | correct (exact public answer, halted, no fault) |
|---|---|---:|---|
| the 13 recorded (traces, the counterexample, two held-out tasks per family) | inline / token / zero | 3,469 / 3,559 / 3,469 | 12 / 12 / 2 of 13 (the counterexample `nested(0 + 16)` fails, as in the paper; zero is the skill-disabled control) |
| the 424 in-range held-out tasks | inline / token | 111,112 / 114,040 | **424 / 424** each |
| the 60 sealed tasks (the paper's failing nested tasks) | inline / token | 18,780 / 19,140 | **0 / 60** each, the paper's result |

That is 1,007 conversations and 273,569 microticks, all equal to the shipped program. The recorded set's microtick
counts are the self-improve inference gate's (3,469 and 3,559). Results: `docs/results/reglu_incircuit/
unified_recorded.jsonl`, `unified_tasks.jsonl`. `test_shared_forward_on_agent` and
`test_unified_answers_like_the_shipped_agent` re-check a part of this.

**Training is still exact in the unified program.** One step from `step_06000` ran in the unified program (`lockstep_agent.py --unified`, `unified_train.json`), with
answer mode compiled in and idle. All 6,381 ticks matched: the skipping and non-skipping executors were bit-identical,
the registers equalled the decode, `dom` = 0 with no fault, and every region the reference wrote was equal. The end
state equals `Trainer.step`.

**The combined run** (`unified_run.py combined`, `docs/results/reglu_incircuit/unified_combined.jsonl`):


1. **Answer** `nested(0 + 12)` inline with live slot 0 (`step_06000`), in lockstep with the shipped program: 313
   microticks, answer 80, correct.
2. **Train one step** of the candidate (version 2) in the same program. Every tick matched the reference, the end
   state equals `Trainer.step` (t = 6001, gmul 11,930), and the live versions are unchanged.
3. **The judge adopts.** It copies the candidate into live slot 1 and flips the pointer. These are host writes; the
   program has no port that can write a live slot, and `test_executor_faults` shows the executor refusing a write aimed
   at one.
4. **Answer again.** The new conversation pinned live slot 1. It ran in lockstep with compile_graph's program (the
   shipped construction) built with the trained weights: 313 microticks, the same answer, and logits that differ from
   step 1's, so the new weights are the ones in use.

**Time.** The C executor runs on one thread. The machine was shared during these runs (load average ≈ 6, other jobs running),
so these are measurements, not benchmarks.

| | every gate evaluated | skipping disabled units |
|---|---:|---:|
| one answered token (6 microticks; the 13 recorded, inline) | 218.7 ms | **≈ 20–21 ms** (the 1,007 conversations above: 19.6–21.4 ms) |
| one training step (6,381 ticks, from `step_06000`) | 230.8 s | **77.9 s** (the training-only program: 188.7 s and 63.0 s, measured earlier on a quieter machine) |
| build | 15.2 s, 2.66 GB peak, 8.29 M wires, 25.7 M edges | |

A token costs about 11× less with skipping, because an answer microtick runs one unit: F or H, plus the always-on S
unit.

## The Z units: the loop's own data, in tern, in the circuit

Status: **built and exact.** The unified program now writes its own training batches: the task generator, the
labeler and the training buffer, as the self-improve loop's pre-registration specifies (Fuzzer v1, the labeler,
amendment 2). Started from the agent's `step_06000`, it reproduces the native loop's run: the same batches and the same
state hashes.

**Written in tern** (`tfs/tbuild/z.tern`), on the tern ReGLU builder (`tfs/tbuild/`: builder, lo, ops). This is route
(b) rather than a toolnet wire net, because the builder's gates carry intervals. The generator and the labeler are
sound by construction: no output needs an assume, except the imported skill's, held to its domain as in the agent.
They also use the training tick's own operations (lowbias32, constant divisions, one-hot picks), so the eventual all-tern
build includes them as they are. The tern program builds two sub-circuits, and `tfs/reglu_zunit.py` splices each tern
program gate for gate into the Python build, with the intervals the tern build proved. Python is only the harness and
the reference: the data bundle, the ROMs, the splice, and the self-improve loop's batch (its fuzzer, labeler and
driver assembly).

- **The generator** runs in the always-on S unit and computes the next buffer cell's addresses. For the cell's slot
  j it draws lowbias32((j + prng_key(F, ctr)) mod 2³²). The fuzz seed F is a wire read from the judge's protected
  region, so the replicate streams are data, not programs. The draw then selects one of:
  - a repair slot's entry: the draw mod the size of the TRAIN repair table;
  - a leaf slot's corpus row: the agent's leaf pairs, a constant list;
  - a corpus slot's row: the draw mod the number of corpus pairs.
- **The labeler** is unit Z, and writes one buffer cell per tick. For a repair row it writes the actor-local
  conversation of the entry (kind, a, b, book, depth) in the row's mode:
  - **Templates:** the teacher's templates, as tables over (template, position) for this position and the next, with
    symbols for a, b, the book, the skill's token and the answer. A chain that would delegate at depth 2 answers
    UNKNOWN.
  - **Answer:** from the compiled skill net (imported gate for gate) run on the leaf's visible question.
  - **Label:** from the codebook table.
  - **Inline shift:** the skill's one-hot through the frozen projection, at the PUBLISH position.

  Leaf and corpus rows are copied from the agent's corpus ROM, with their shift stored as a projection index.
- **The buffer** has two halves. During step k's weight-gradient sweep (640 of its ticks), Z writes step k + 1's 16
  rows into the other half; step k + 1 trains on them. A fill mode writes a run's first batch.
- **SEALED is never representable.** The generator can only address entries of the repair-table ROM. That ROM is
  built from the TRAIN tasks, and every entry is checked to be a TRAIN pair when it is loaded. SEALED and DEV pairs
  are not in memory, so no draw, address or register value can produce one. The ROMs and the judge's region are
  protected: no program write port can change them.
- **Opt-in.** `Shape.zunit` and `Shape.t0` turn this on; t0 makes the schedule count from the run's first step, the
  driver's rate. Without them every program is unchanged, and the tern builder's hash tests still pass.

| check | result |
|---|---|
| the two Z circuits alone, the first segment (50 steps) of seeds 10, 11, 12 | every batch equals the loop's (tokens, targets, shift rows of all 16 rows); every repair row's hash equals the loop's `examples.jsonl`; each segment's buffer hash equals its ledger's `buffer_examples_sha256` |
| the unified program with Z, d128 | **7,992,703 gates** (Z: 5,658 + 10,873 before the splice) |
| fill + one step from `step_06000`, seed 10 (`zunit_step.jsonl`) | the fill writes the loop's step-0 batch; on it, two executors (skipping on and off) are bit-identical at every tick and equal the reference tick; `dom` = 0, no fault; the step equals `Trainer.step`; the batch Z wrote during the step is the loop's step-1 batch; the candidate's state hash, in the native checkpoint format, is the ledger's step-1 hash; 227.0 s / 76.1 s |
| the in-circuit loop, steps 1–5 of seed 10 (`zunit_trajectory.jsonl`) | every batch equals the loop's, and every step's state hash equals the self-improve ledger's: `daa3d670…`, `ecf68686…`, `ceb65bc6…`, `86fe69c6…`, `5e4bed3d…`; 66–86 s per step, skipping |

So the in-circuit loop (generate, label, buffer, train, all in the one program) reproduces the native loop's first
five steps bit for bit. `test_zunit_circuits_reproduce_the_loop` re-checks the circuits on two steps of two seeds.

Not built: the judge's rounds in-circuit (the judge stays outside by design). Replicate streams are a change of F in
the judge's region, but no replicate has been run.

## The unified program

Status: the design below; **built**, see [Answer mode](#answer-mode-the-unified-program-built) above. Where the built
program differs: the imported nets' outputs are held to their domains by assumes, and the shift is written to memory
for the CUT block.

The aim is **one** ReGLU program, the same gates every tick, that is three things at once:

- the paper's agent: its microtick, the actor controller, the argmax and forced-copy decision, the inline skill and
  its result port, the K/V caches;
- the training units above (S, F, H, B, DW, U);
- the Z units (task generator, labeler, buffer).

A **mode** register in the state picks what each tick does by setting the units' task registers and enables, as the
phase does now. There is no per-mode or per-phase program, and nothing below needs one. The agent's three delivery
modes, today three programs (`inline.npz`, `token.npz`, `zero.npz`), become a register too. They differ only in data
selection: which `live` signal is read, whether the skill's shift is added after block CUT or its token is forced at
finish, and whether the shift is multiplied by 0.

### 1. The shared forward: the same gates, with addresses and masks as data

The agent decodes with one flat cache of 160 slots. Its mask is keep = (owner(query) = owner(key)) and key ≤ query
(`examples/wire/region_mask.tern`), and RoPE runs at the **actor-local** position: the count of rows the actor sees.
Under that mask an actor attends to exactly its own earlier tokens at local positions 0..j. That is a causal window
over the actor's own sequence, the mask the training rows use (the agent was trained on actor-local rows).

So the unified program keeps the K/V cache in memory **addressed by (layer, block, slot)**, where a block is an
**owner** in answer mode and a **window** in training. The F unit's mask is [slot ≤ pos] in both modes, so its gates
are identical and only the block address differs. Isolation between actors becomes addressing: an actor cannot read
another actor's keys because they are in another block. The paper's runtime check `forbidden_attention_nonzero = 0`
therefore holds by construction rather than by a mask per query.

Checked on the paper's conversations: the recorded nested and chain traces, the out-of-range counterexample `nested(0 +
16)`, and the first two held-out tasks of every family, 13 conversations × 2 delivery modes, from `step_06000`
(`scripts/research_reglu_incircuit/decode_vs_train.py`, `docs/results/reglu_incircuit/decode_vs_train.json`):

| comparison | rows | result |
|---|---:|---|
| the decode forward (`actor_mid.Clock` on `intref_hybrid_decode`, the reference the shipped program equals microtick for microtick: `recurrent_actor.compare`, the self-improve inference gate) against `Trainer.forward` on each actor's own sequence as one window, with the skill's shift as the latent ledger at CUT | 1,167 rows × 4 blocks | **every block's residual and every logit equal** |
| the same decode run by the **training tick's F unit** (`tfs/reglu_tick_ref.unit_F`, which the gate F equals tick by tick at tiny shapes) with the cache addressed by (layer, owner, local position), and the head's forward for the logits | 1,167 rows × 4 blocks | **equal** |

The integers agree even though the decoder stores K/V as (levels, scale) and forms the score as s·(q·n): the products
are the same integers. In these conversations the longest actor is 37 local tokens (≤ 40, the training window), there
are at most 3 actors, and the longest conversation is 64 tokens. `test_shared_forward_on_agent` re-checks two of the
conversations in both modes; it skips where the checkpoint is absent.

The design choice this forces is the **width of an owner block**:

- Owners come from the controller's `serial`, which opening a child increments and nothing reuses. They are bounded
  only by the budget (80 tokens), so the region needs NB_a owner blocks (16 proposed); a 17th owner is a fault into
  `dom`.
- An actor's local length is bounded only by the budget. The shipped cache would let an actor run past 40 local
  tokens, a length the model was never trained on; the proposed 40-slot block **faults** there instead.
- So the replay below holds on conversations whose actors stay within 40 local tokens, which is every recorded one.
- The alternative is 80-slot blocks: the F unit attends 80 keys, about 0.2 M more gates (estimate), and training uses
  40 of them under the same mask.

### 2. Weights in memory: gates saved and added

The shipped agent selects every weight with the layer one-hot from constants, and writes and reads the K/V cache
through multiplexers over all 4 × 160 slots. The self-improve rebuild with weights as state ports (`w_*`) is
6,988,900 gates. Memory ports replace both the selection and the multiplexers. The counts below are the toy's
provenance split (`docs/results/reglu_scaling/D128_L4_H4_N160_V85_F8.json`, 5,914,489 gates on the same pipeline);
the entries marked estimate are estimates:

| change | gates |
|---|---:|
| K/V cache writes (5-gate mux on every element of every slot of every layer: KT, VT, KS, VS) | −967,608 |
| K/V cache reads (layer one-hot select) | −549,120 |
| attention over the actor's 40-slot block instead of 160 slots: softmax, scores, dots, mix (¾ of each) | −2,051,000 (estimate) |
| weight selection by the layer one-hot (`weights.*`), the embedding table's token one-hot, the token/owner/position memories' muxes | −101,900 |
| RoPE rows selected by the position one-hot (2.3 N D/H per table) | −23,600 (estimate) |
| weights dynamic instead of constant (the tied head and E table, row-scale products; the dense products were already of selected, changing weights) and the 63-bit checked `round32` | +700,000 (estimate, from the self-improve rebuild's +1.08 M less its layer selection) |
| **the agent with memory, the shipped lowering** | **≈ 2.92 M (estimate), against 5,908,241** |

The unified program would be lowered once, through the tick's lowering (`reglu_block_ops`, decompositions sized from
build-time intervals), which is cheaper still. The tick's F unit is one block for one token over 40 keys, ≈ 0.80 M at
d128 (estimate, §5). In the shipped pipeline the same work is ≈ 2.0 M: its softmax costs 3,526 gates per (head, key),
against ≈ 1,130 here. The agent then costs F, plus the head's forward (≈ 0.17 M), plus its compiled control (decision
and argmax, actor controller, phase and mode decode, skill, result port, latches: ≈ 30–50 k from the toy's
provenance), **≈ 1.0 M (estimate)**.

### 3. The mode schedule and adoption

**Registers.** `mode` (answer / train / idle), the training trajectory `traj`, each conversation's pinned weight
version, the agent's own registers (phase, at, regs, ctx, …) and the training schedule's τ. Each unit's task comes
from one of two decoders: the agent's microtick schedule (six per token: begin, blocks 0–3, finish) and the training
schedule. A unit takes the training task when there is one and the conversation's otherwise, so the merge is a fixed
priority over the units and stays deterministic.

**Interleaving.**

- *Sequential (default):* the mode switches only at step boundaries and token boundaries.
- *Co-scheduled (option):* during a training step's DW and U sweeps (3,660 of 6,381 ticks) the F, H and agent units
  are idle, so an answering conversation can run its microticks on them in the same ticks. Its cache blocks and
  registers are disjoint from training's, and it reads weights the circuit cannot write (below).

During the FB sweep the conversation stalls, which means its phase register holds. Either way the run is a fixed
function of the initial state, so replay is exact.

**Versions.** The weights and their whole rule state (P, m, W8, e, r2, c: ≈ 950 k cells) are kept in five versions:

| version | written by | read by |
|---|---|---|
| L0, L1: the live double buffer, and the pointer to the current one | **the judge only** | answer mode (a conversation pins the pointer at its start) |
| C: the candidate | the circuit (training, traj = C) | answer mode in the judge's evaluations; the judge's snapshot |
| R1, R2: the confirmation replicates | the circuit (traj = R1 / R2) | the same |

**What the loop cannot write.** Each write port's region binding is fixed in the program. The rule unit's write ports
are bound to versions C, R1 and R2 only, and their version field is clamped by gates, so the circuit has no wire that
can reach L0, L1 or the pointer. The executor also enforces per-region write protection, and a write attempt to a
protected region is a hard error, not a fault. The same holds for:

- the judge's configuration region: the step budget, the seeds and fuzz-stream instance, the DEV prompts the judge
  posts;
- every ROM: RoPE tables, codebook, projection, the TRAIN-only repair table, corpus rows, templates.

SEALED tasks are never in memory. The ledger, the judge's code and its pins stay outside, as now.

**The judge's interface** (outside, every action in the hash-chained ledger with the memory's state hashes):

1. Post a budget: R steps of trajectory C. The circuit trains, counts its steps into a register, and stops at the
   budget, raising `done`.
2. Snapshot C (hash its regions).
3. Evaluate: post DEV prompts into the prompt region and run answer mode with the conversations pinned to C. Each run
   is checked in lockstep against the tensor reference, as now.
4. On a pass, copy the live version into R1 and R2, post their fuzz-stream instances and budgets, and let them train.
5. Adopt: write C into the inactive live slot and flip the pointer. Conversations already running finish on the
   version they pinned.

Every write the judge makes is a host write at a quiescent tick: no step is mid-sweep and no pinned conversation reads
the slot being written. Changing the program, which includes any newly compiled circuit, stays a person's approval
(docs/rsi.md); the program hash is pinned in the ledger.

### 4. Bit-exact replay against the shipped agent

The state layout changes. A slot is now (owner block, local position) instead of a flat index, K/V live in memory,
there is no mask register over 160 slots, and the program is a different set of gates. So "the same" cannot mean equal
programs or equal states. It means equal **values**, under a fixed map between the two layouts, at defined boundaries.
The shipped program's flat slot s holds token t[s] of owner o[s] at local position j[s], and the unified program keeps
that row at (o[s], j[s]). With the checkpoint's weights in L0, mode = answer and each of the three delivery modes, the
requirement is the following.

On every conversation of the self-improve inference gate (the paper's recorded traces, its counterexample, and the
held-out tasks), and beyond it every held-out task of `actor_mid_data.cases()`:

- **Per conversation:** the token stream, owners, local positions, forced flags, the 14 actor registers at each token
  commit, the skill events (at, owner, depth, result, delivered), the public answer, halt and fault, and the number
  of microticks to halt.
- **At every token boundary** (after finish): the logits register, the residual x, xlast and tlast, pending, the latched
  ctx values (token, address, owner, local, forced, candidate, before, live, skill vector), and the token, owner and
  position memories under the map.
- **At every microtick boundary:** the residual after each block, the K/V row written by that block (the shipped
  (levels, scale) equals the unified row's levels and scale), and the attention probabilities over the actor's own
  keys. The shipped probabilities are 0 on every other key; `forbidden_attention_nonzero` = 0 both ways.
- **Not compared:** gates and wires (provenance and patch addresses are per program; the lens tools would be rebuilt
  on the new one), the shipped mask register, its free cache slots, and `dom`, which is new and must stay 0.

The forward part of this is now checked through the chain shipped program = Clock (paper; self-improve gate) = per-actor
window rows (§1 above) = the tick's F unit (gate = reference at tiny shapes). The agent's control units would be lowered
from the same tern nets (controller, mask, phase, decision, skill, result port) that compile_graph flattens today, so
their outputs on the same inputs are the same integers. What remains is the end-to-end lockstep of the built unified
program against the shipped `PackedNetwork` on the list above: `reglu_selfimprove_infer.lockstep` with the layout map
added.

### 5. Size of the unified tick

| part | per tick at d128 (estimate) |
|---|---:|
| training units S, F, H, B, DW, U (§5 of the tick; F and H's forward are shared with answer mode) | 7.91 M (measured) |
| the agent's control: decision and argmax over 85, controller, mask-free addressing, phase and mode decode, skill and result port, latches (toy provenance ≈ 25 k plus the argmax tournament) | ≈ 0.03–0.05 M |
| Z: one fuzz draw (≈ 2 k), the table index (mod 1,152), template selection per position (≈ 1–2 k); the skill is shared with the agent's | ≈ 0.01 M |
| versions, pins and mode registers (addresses only) | ≈ 0 |
| **unified tick** | **≈ 8.0 M (estimate)**; ≈ 8.2 M with 80-slot owner blocks |

That is about 2.1 M more than the shipped agent (5,908,241), and the extra buys training. Per answered token, all six
microticks running every unit come to ≈ 48 M gate evaluations (shipped: 35 M). An executor that skips disabled units
evaluates ≈ 4 M per token, because the attention is over 40 keys and there is no cache multiplexer (estimate).

The d128 sizing command of §5 still applies: it measures the training units, which are ≈ 99% of the unified tick. The
agent's control and Z units are not implemented in `tfs/reglu_tick.py` yet; when they are, the same command will
measure the whole unified tick, and `--plan` will grow the answer schedule.

### Can it stay one function?

Yes, as far as this design goes; nothing above needs a per-mode or per-phase program. The two choices to confirm are
the owner-block width (40 with a fault, or 80) and whether conversations may be co-scheduled with training's DW and U
sweeps or only run between steps.

## Open questions and what is not known

1. **d128 numbers:** measured (§5). The tick at d128 has run in lockstep for one step only; the long-run domains are
   open (item 6).
2. **The executor:** built ([above](#the-executor-with-addressed-memory)). A multi-threaded executor is not written;
   the times are one thread.
3. **Addresses:** every port's address is computed by gates from the task registers. The token-dependent rows avoid
   a two-tick pipeline: they are taken through the token's one-hot.
4. **Z** (fuzzer, labeler, buffer in gates): designed above, not lowered.
5. **One function with inference:** built ([Answer mode](#answer-mode-the-unified-program-built)), with the Z units
   ([above](#the-z-units-the-loops-own-data-in-tern-in-the-circuit)). Not built: co-scheduling, and answer
   conversations in more than one owner set at a time.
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
uv run python scripts/research_reglu_incircuit/decode_vs_train.py --out decode_vs_train.json   # the shared forward
# threads (d128, one heavy job): per tick against one thread, timed steps, answering, the level profile
nice uv run python scripts/research_reglu_incircuit/unified_run.py zstep --configs 4:0,4:1
nice uv run python scripts/research_reglu_incircuit/unified_run.py ztime --threads 4 [--no-skip] [--min-width 1024]
nice uv run python scripts/research_reglu_incircuit/unified_run.py replay --cases recorded --threads 4
nice uv run python scripts/research_reglu_incircuit/level_profile.py --z
```
