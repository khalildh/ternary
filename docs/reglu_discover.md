# ReGLU discover: a hypothesis-free mechanism screen on the recurrent ReGLU toy

Every mechanism in [reglu_lens.md](reglu_lens.md), [reglu_gates.md](reglu_gates.md) and the paper's "Looking inside
ticks" was found by looking where we expected: cache entries, heads, FFN codes, sites chosen by hand. The paper's
Limitations say so: *we have not shown that the method finds a mechanism nobody knew to look for.* This page runs the
test. Every gate group and every state carrier of the shipped circuit is ablated, on six task families, with no site
chosen by hand. Then every high-effect unit is checked against the known story, written down before the screen.

- Code: [tfs/reglu_discover.py](../tfs/reglu_discover.py). Python, not tern: it drives the lens's ctypes executor, the
  `.npz` archive and the provenance sidecar, none of which tern can load.
- Tests: [tests/test_reglu_discover.py](../tests/test_reglu_discover.py).
- Results: [results/reglu_discover/](results/reglu_discover/).

```sh
uv run python -m tfs.reglu_weights && uv run python -m tfs.reglu_lens provenance   # archive + sidecar
uv run python -m tfs.reglu_discover split                 # the pre-registered tasks and donors
TERN_THREADS=2 nice uv run python -m tfs.reglu_discover screen          # screen_<family>.json
uv run pytest -n0 -q tests/test_reglu_discover.py
```

## 1. Protocol (pre-registered)

Written and committed before any screen result was computed. The only runs before this commit were timing runs and
tests on training-set leaves (`('leaf', 1, 2, 0)` and `('leaf', 3, 5, 1)`), which are not in either half below.

**Substrate.** The shipped inline circuit (`inline.npz`, program `403804a7…`), on the lens's exact executor. Every
replay is exact; there is no sampling and no noise. One trained model, one seed.

**Tasks.** Held-out tasks of six families: `leaf`, `delegate`, `nested`, `deep` (its answer is `UNKNOWN`: the
runtime's depth limit), `chain`, `siblings`. The split is by operands, so no operand tuple is in both halves:

- The distinct operand tuples of each family (`(a, b)`; for a chain `(a, b, c)`) are taken in order of first
  appearance. Even rank goes to SCREEN, odd rank to CONFIRM.
- From each half, one task is drawn with seed 20261112 (`task_split`).
- Its **donor** is the next task in the same half (cyclically) with the other book and other sums (`differs`). Within
  a family all tasks have the same length, so the two runs have the same microtick schedule.

| family | SCREEN task → donor | CONFIRM task → donor |
|---|---|---|
| leaf | (13, 15, B) → (0, 12, A) | (14, 10, B) → (15, 11, A) |
| delegate | (4, 7, B) → (4, 10, A) | (9, 1, B) → (13, 1, A) |
| nested | (13, 15, B) → (0, 12, A) | (5, 3, A) → (7, 4, B) |
| deep | (6, 11, B) → (7, 11, A) | (14, 10, B) → (15, 11, A) |
| chain | (5, 2, A, 5) → (0, 0, B, 3) | (2, 4, B, 0) → (4, 1, A, 6) |
| siblings | (1, 9, B; 3, 5) → (2, 7, A; 7, 4) | (15, 2, B; 10, 7) → (5, 3, A; 7, 11) |

**Units: all of them, by rule.**

- *Gate units.* Each of the provenance's 77 (source component, kind) groups covers all 5.9M gates; each is crossed
  with the 6 microtick phases (begin, block 1–4, finish), giving 462 units. The intervention forces the group's
  wires to the donor run's values at every tick of that phase, for the whole conversation.
- *State units.* Each of the 42 state ports (token memory, prompt, owners, positions, caches KT/KS/VT/VS, the residual
  and logits registers, every controller and `ctx_*` register). The intervention forces the port's entries in the
  input state to the donor's at every tick, so the carrier's whole trajectory is resampled.
- An *exact no-op* unit has values equal to the donor's at every tick, so forcing it changes nothing. It is recorded
  as effect 0 without a run.

**Effect.**

- The *answer* is the root's tokens after its last `PUBLISH`, before `RET` (two tokens for siblings).
- *Category:* kept, the donor's answer, other, truncated, or fault.
- *Margin:* m = L[clean token] − max over v ≠ clean of L[v]. It is read from the logits register in the input state
  of the answer's begin tick, taking the minimum over answer tokens.
- *Effect size:* e = (m_clean − m) / m_clean. It is defined only when every token before the answer and every owner
  matches the clean run.
- *High-effect:* the answer changes, or e ≥ 0.5.
- *Ranking:* changed answers first, then e.

Resampling (not zeroing) is the primary ablation, because it keeps values on the distribution. It has a consequence
stated in advance: within a family, control registers that are equal in both runs are exact no-ops. Dependence on
them is tested separately (below).

**Screen steps, per family (SCREEN pair).**

1. All 504 units, ranked.
2. *Localization.* The top 40 high-effect units are bisected over **atoms**, up to 64 runs each:
   - a gate unit by position (the ticks of one position's forward);
   - a position-indexed port (`p t o j c ctx_k`) by entry;
   - a cache port by (block, position);
   - any other register by position window.

   The bisection returns single atoms that are high-effect alone. It also returns **joint sets**: groups that are
   high-effect while neither half is.
3. *Pairs.* The 8 strongest units below threshold (not no-ops): all 28 pairs.
4. *Joint complement.* All live units below threshold, forced together. If that is high-effect, ddmin (up to 150
   runs) finds a 1-minimal jointly necessary subset.
5. *Runtime → learned channels* (static, exhaustive, once): every edge into a learned or model gate from a compiled
   gate or a state input (`runtime_inputs`).

**Known story** (`known`, `known_state`). Each localized atom is classified by (component, phase, position role).
The role is the position's own token (number / answer / book / + / structural), its kind (prompt / compiled copy /
learned), what its forward writes, and whether its actor is a direct leaf. The rules encode
[reglu_lens.md](reglu_lens.md) §4 and §6–8:

| mechanism | rule |
|---|---|
| sum path (the skill) | skill / `ctx_skill` / `ctx_tail` / `pending` units in a leaf actor; a leaf's operand token at begin, compiled side only |
| compiled copy | compiled units, or the begin tick, at a copied position; token memory of copied positions |
| decoding | readout (`final.norm`, `unembed`, logits, `clock.decision`), embedding, `x` at begin ticks; readout and `x` at the finish of a writing position |
| number code | blocks 1–2 (begin, b1, b2) at a number position outside a leaf actor; cache: the block-2 row of a number |
| operand read | b2–finish at a position whose forward writes a learned number |
| book path | begin–b4 at `BOOK` / `+`; cache: the block-4 row of `BOOK` / `+` |
| book × sum | b3–finish at a leaf's `PUBLISH` (the forward writing the label) |
| answer up-path | b1–finish at a non-leaf forward writing the answer; begin–b1 of a copied answer; cache: the block-1 row of a copied answer |
| book written into a question | b1–finish at a forward writing a learned `BOOK` (behaviour known, mechanism not traced) |
| prompt input | the prompt register `p` and prompt token memory |
| the answer slot itself | token memory at the measured answer positions |

A site is **explained** if every atom matches a rule; otherwise it is **unexplained**. The table is fixed in this
commit. Any later change is reported as a change, and the original classification is kept beside it.

**Structure the known story doesn't predict.** Each check is defined in advance:

- (a) an unexplained site;
- (b) a joint set from the bisection, a high-effect pair, or a high-effect joint complement;
- (c) a learned unit that is high-effect in at least 4 of the 6 families with an unexplained site in any of them;
- (d) a sign flip: a unit whose aligned e ≤ −0.25 (the donor's values *raise* the margin) in one family while it is
  high-effect in another, or opposite-sign sites inside one unit;
- (e) a carrier between actors other than token memory: any unexplained site whose position's owner differs from
  the answer's reader;
- (f) any runtime → learned edge outside the known interface: cache reads into attention, the mask into the scores,
  the phase into weight selection, the residual / last-token registers, RoPE positions, the skill's injection.

**CONFIRM.** Each unexplained finding gets a hypothesis, written in §4 before its test. The test runs on the CONFIRM
pair of the same family, plus other families' CONFIRM pairs if the hypothesis is general, exactly. Compute permitting,
the full screen is also rerun on the CONFIRM pairs, to replicate the classification, including a null.

**What counts as a null result.** No unexplained high-effect site after classification, no joint set or high pair
that is not made of explained atoms, a joint complement below threshold (or a ddmin set made of explained atoms), and
no unexpected runtime → learned channel. If that happens, this page says so.

**Limits stated in advance.**

- One model, one seed, one task (and one donor) per family and half.
- Resampling within a family cannot see a dependence on anything equal across the family's tasks: structure, control
  flow, positions.
- Localization is capped. Units beyond the top 40, or bisections beyond 64 runs, are reported as truncated.
- The known-story table is coarse (position × phase × component), so "explained" means "consistent with the known
  story at this granularity". It does not mean "fully understood".
