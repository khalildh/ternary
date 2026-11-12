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
TERN_THREADS=2 nice uv run python -m tfs.reglu_discover screen --families nested --workers 1   # screen_nested.json
uv run python -m tfs.reglu_discover summary               # summary_screen.json
uv run python -m tfs.reglu_discover boundary              # runtime_inputs.json
uv run python -m tfs.reglu_discover confirm [--tests H4 --families siblings]   # confirm_hypotheses*.json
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

## 2. Deviations from the protocol (recorded as they happened)

- **Compute.** The first screen ran all six families in one process. It was killed by the tool's 2 h background
  limit after `deep` had finished; the `siblings` and `nested` runs were lost during localization. They were rerun
  unchanged, one process per family, with a checkpoint of the unit pass (`*.partial.json`).
- **Whole-port muxes are not localized by position.** Some gate groups carry a whole state port from tick to tick:
  `cache.write.*`, `cache.read.*`, and the `state.*` next-state muxes. Forcing one of them at one position's tick
  replaces every row of the port at once, so a "position" atom is not a site. These units are listed in
  `carriers_not_localized`. Their content is what the state units' (block, position) and entry atoms refine. This
  rule was added after the first run and before `nested`, `siblings`, `chain`, `delegate` and `leaf` were screened;
  `deep` has no high-effect unit, so it is unaffected.
- **The top-40 cap cuts by tie order.** Every unit that changes the answer while the prefix also changes has
  e = None, and these ties keep unit-list order (gate units before state units). In families with more than 40
  such units, the state units were not localized. `not_localized` counts them per family. The state-carrier
  questions that matter are answered by the targeted runs of §4.
- **Full CONFIRM rescreen dropped.** The screen took about 5 h, more than planned, so the CONFIRM half runs only
  the targeted hypothesis tests of §4, not the whole screen again.

## 3. Screen results

Evidence: [screen_\<family\>.json](results/reglu_discover/) (every unit's outcome, the ranking, the localized sites,
the pairs and the joint complement) and [summary_screen.json](results/reglu_discover/summary_screen.json).
Everything below is one task and one donor per family, from one model.

| family (SCREEN task → donor) | live units | high-effect | localized sites | explained | unexplained | joint complement → ddmin minimum |
|---|---:|---:|---:|---:|---:|---|
| leaf (13+15, B → 0+12, A) | 284 | 56 | 56 | **56** | 0 | donor's answer → {`cache.write.KT`@b4, `kv.quant.K`@b4}: e = 0.54, answer kept |
| delegate (4+7, B → 4+10, A) | 284 | 70 | 146 | 137 | 9 | donor's answer → {`ffn.xy`@b3, `ffn.norm`@b4}: donor's answer |
| nested (13+15, B → 0+12, A) | 284 | 69 | 269 | 260 | 9 (+3 truncated) | donor's answer → {`kv.quant.K`@b4, `kv.quant.V`@b4}: our sum, donor's book |
| deep (6+11, B → 7+11, A) | 265 | **0** | 0 | — | 0 | kept (all 265 live units forced together) |
| chain (5+2 then +5, A → 0+0 then +3, B) | 284 | 89 | 178 | 170 | 8 joint (+3 truncated) | donor's answer → {`ffn.xy`@b3, `ffn.norm`@b2}: a third label |
| siblings (1+9, 3+5, B → 2+7, 7+4, A) | 284 | 69 | 295 | 292 | 3 (+3 truncated) | donor's answers → {`ffn.xy`@b3, `cache.write.VS`@b4}: e = 0.65, answers kept |

Of the 504 units, 220 per family (239 in deep) are exact no-ops: equal to the donor's values at every tick. They
include every control register (`regs`, `at`, `phase`, `o`, `j`, `c`, `budget`, `fault`, `pending`, the `ctx_*`
control flags), as reglu_gates.md found. The only live `ctx_*` registers are the data registers `ctx_token` and
`ctx_skill`, and neither changes the answer.

**What the hypothesis-free ranking recovers on its own.** The answer's two parts separate by which units carry them.
Take the nested pair: our answer is `label4` = (sum 28, book B), the donor's is `label26` = (sum 12, book A).

- Every unit at block 2 that changes the answer, and the skill units (`skill.add`, `skill.projection`,
  `skill.result_port`), writes `label14` = **the donor's sum in our book**.
- Every block-4 attention and FFN-input unit writes `label19` = **our sum in the donor's book**.
- Keys don't carry the operand: `state:KT` and `state:KS` keep the answer (e = −0.09, −0.01), while `state:VT`
  changes it.

The same split shows per answer token in `siblings`. This is the paper's story (operands through block-2 values, the
book through block 4, the sum through the skill), found without choosing a site.

**Deep.** No unit changes `UNKNOWN`, and none moves its margin by more than 3.3%. Forcing all 265 live units together
keeps it too. The depth-limit answer does not depend on any task content the donor changes; with this donor, that is
operands and book.

**Classification.** 944 localized sites; **915 match the known-story table**. By mechanism, summed over families:

| mechanism | sites |
|---|---:|
| number code | 156 |
| operand read | 148 |
| answer up-path | 123 |
| decoding | 122 |
| book path | 97 |
| book written into a question | 86 |
| compiled copy | 64 |
| book × sum | 63 |
| sum path | 47 |
| prompt input | 7 |
| the measured answer slot itself | 2 |

The rest, all in the long multi-actor families:

- **The root's `DONE`, blocks 1–2** (delegate: 9 sites, nested: 9). The `DONE` copied right after the returned
  result, just before the root's final `PUBLISH`. In delegate, forcing it changes the answer; in nested, it keeps
  the answer at e = 0.53–0.61. No rule covers it: the known up-path reads the copied *label* at block 1. → H1.
- **The second copied result in siblings, block 2** (3 sites): forcing it changes the second answer token to the
  donor's. → H4.
- **Joint sets in chain** (8 units): blocks 1 and 4 inside the second leaf actor, high only over positions 27–51
  together. → H5.
- **Truncated bisections** (9): `clock.decision`@begin, the clock's token choice, which forces the written tokens
  themselves. Classified as decoding by rule once localized; not pursued.

**Pairs.** All high pairs (16–17 per family, none in siblings) are FFN groups of two adjacent blocks. Each is a sum of
margin losses that crosses e = 0.5 (nested: 0.415 + 0.147 alone, 0.625 together); the answer is kept. There is no
redundancy among the top sub-threshold units.

**Joint complements.** In every family but deep, forcing all of the 195–228 live sub-threshold units together writes
the donor's answer: the effects that are small one by one add up. The ddmin minimum is a pair in each family (15–32
runs, complete):

- *leaf:* the block-4 key through two groups (its quantizer and its cache-write mux). This is one carrier counted
  twice; e = 0.48 and 0.50 alone, 0.54 together, answer kept.
- *siblings:* FFN3 (the sum side) with block-4 value scales (the book side): e = 0.43 and 0.02 alone, 0.65
  together, answers kept. The interaction is super-additive.
- *delegate:* FFN3 with FFN4's input norm. Kept alone (e = 0.50, 0.25), the donor's answer together.
- *chain:* FFN3 with FFN2's norm. Kept alone (e = 0.27, 0.12), a third label together.
- *nested:* block-4 K with block-4 V. Kept alone (e = −0.05, −0.06), our sum in the donor's book together. Tested as
  H3.

Four of the five minima pair a sum-side group with a book-side group, or the two halves of the book path. That is
what the bilinear (sum × book) combination of reglu_lens.md §6 predicts: moving one factor alone does not move the
product past the other. It is consistent with the known story, but it is a joint dependency the single-carrier trace
could not have shown.

**Checks (c)–(f).**

- (c) Cross-family units are high in at least 4 of 6 families, and are the transformer's main path. Their
  unexplained sites are the `DONE` sites above.
- (d) No unit has aligned e ≤ −0.25 anywhere: no sign flips.
- (e) No unexplained site connects actors. Every one sits in the actor that writes the answer, or (chain) in the
  leaf whose label is then copied.
- (f) The static runtime → learned channels ([runtime_inputs.json](results/reglu_discover/runtime_inputs.json))
  are 18 kinds of edge, all in the known interface:
  - the attention mask into scores and softmax;
  - the K/V cache reads into dots and value mixing;
  - the phase net's token, position and layer one-hots into the embedding, RoPE and weight selection;
  - the residual register `x` into the norms and the residual add.

  Nothing else in the runtime reaches a learned or model gate.

## 4. Hypotheses, written before their CONFIRM tests

Formed from the SCREEN `nested` pair: its localization, its joint complement, and targeted forcing of single cache
rows on that same pair (`nested(13 + 15, B)` with donor `nested(0 + 12, A)`, whose answers are `label4` and
`label26`). The CONFIRM tests below have not been run when this is committed.

**H1: the `DONE` relay.** On the SCREEN pair, the unexplained sites are blocks 1–2 at the root's last `DONE`
(position 48). That is a copied structural token, between the copied result label (47) and the `PUBLISH` (49) whose
forward writes the answer. Forcing only `DONE`'s **block-2** K/V row from the donor keeps the answer and cuts the
margin by e = 0.61. Its block-1, 3 and 4 rows give |e| ≤ 0.001. The label's block-1 row flips the answer (the known
up-path); its block-2, 3 and 4 rows do nothing.

- *Hypothesis.* The root's answer forward reads the result twice: decisively from the copied label's block-1 row
  (known), and from a second copy that `DONE`'s forward writes into its own block-2 cache row. That second copy
  carries a large share of the margin but does not decide the token alone.
- *Prediction, per CONFIRM pair of `delegate`, `nested`, `chain`, `siblings` and `deep`* (every family whose root
  receives a `RESULT … DONE` before its final `PUBLISH`):
  - (i) forcing `DONE`'s block-2 row keeps the answer, with e ≥ 0.25;
  - (ii) `DONE`'s block-1, 3 and 4 rows each give |e| < 0.05;
  - (iii) control: the copied label's block-1 row changes the answer (except `deep`, whose donor has the same
    `UNKNOWN` answer).

**H3: the book needs key and value together.** On the SCREEN pair, the joint complement of all 215 sub-threshold
units writes another answer, and ddmin reduces it to {`kv.quant.K`@b4, `kv.quant.V`@b4}. Neither of the two changes
the answer alone; both together write our sum in the donor's book. Restricted to the block-4 rows of the prompt's
`BOOK` and `+`: K alone keeps the answer, V alone keeps it, and K+V gives the donor's book.

- *Hypothesis.* The book is read at block 4 only through the key and the value of those rows *jointly*. A donor's
  key with our value, or our key with a donor's value, still reads our book. The single-carrier trace and the
  paper's entry swaps (K and V together) cannot see this.
- *Prediction, per CONFIRM pair of `leaf`, `delegate`, `nested`, `chain` and `siblings`:* over the block-4 rows of
  every `BOOK` / `+` position of the run, K alone and V alone each keep the answer, and K+V gives an answer with the
  donor's book and our sum, for every answer token.

**Not a hypothesis: the FFN2 × FFN3 pairs.** All 16 pairs of an FFN2 group with an FFN3 group are high-effect
together and not alone. They are additive margin losses, not a redundancy: e = 0.415 and 0.147 alone, 0.625
together (sum 0.561). The answer is kept in every case.

**H4: siblings read the second result at block 2** (added after the H1/H3 CONFIRM runs and the `siblings` screen,
before its own test). On the SCREEN `siblings` pair, the unexplained sites are block 2 at the root's *second* copied
result label (position 49). Forcing block 2 there makes the root write the donor's second label as its second answer
token; the first token is kept. The known up-path reads the copied result at block 1.

- *Hypothesis.* The forward that writes the second answer label reads the second copied result from that label's
  block-2 row, not only from its block-1 row.
- *Prediction, CONFIRM `siblings` pair:* forcing that label's block-2 row (K+V) alone changes the second answer
  token and keeps the first.

**H5: the book of a leaf can be redundant across rows** (added after the `chain` screen, before its test). The
`chain` screen's joint sets reduce, inside the second leaf actor (ddmin on the SCREEN pair), to:

- block-4 K (`kv.quant.K` or `attn.qkv`) at `BOOK` and `+` jointly: our sum, the donor's book;
- block-1 softmax at `BOOK` and the two operand positions jointly: our sum, the donor's book.

No single position changes the answer.

- *Hypothesis.* In that leaf, the book reaches the label through several rows redundantly, so no single row decides
  it.
- *Prediction, CONFIRM `chain` pair, the same ddmin over the second leaf's positions for `attn.softmax`@b1,
  `attn.qkv`@b4 and `kv.quant.K`@b4:* each minimal set has at least two positions, every position alone keeps the
  answer, and the set gives the donor's book with our sum.

## 5. CONFIRM results

Evidence: [confirm_hypotheses.json](results/reglu_discover/confirm_hypotheses.json) (H1, H3),
[confirm_hypotheses_H4.json](results/reglu_discover/confirm_hypotheses_H4.json),
[confirm_hypotheses_H5.json](results/reglu_discover/confirm_hypotheses_H5.json) and
[confirm_h1_same_answer.json](results/reglu_discover/confirm_h1_same_answer.json). All runs are on the CONFIRM pairs
of §1 (operands disjoint from SCREEN) and exact. `python -m tfs.reglu_discover confirm [--tests H4 | H5]`.

**H1: the `DONE` relay.** Each cell forces one cache row of the root's last `DONE` (or of the copied label just
before it) from the donor. It shows e, and the answer when it changes.

| family (CONFIRM) | DONE b1 | **DONE b2** | DONE b3 | DONE b4 | label b1 (control) | DONE b2, K only | DONE b2, V only |
|---|---:|---:|---:|---:|---:|---:|---:|
| delegate (9+1, B → 13+1, A) | 0.000 | **changes → donor's** | −0.003 | 0.001 | changes → donor's | 0.107 | 0.880 |
| nested (5+3, A → 7+4, B) | 0.000 | **0.647** | −0.008 | −0.005 | changes → donor's | 0.037 | 0.806 |
| chain (2+4 then +0, B → 4+1 then +6, A) | 0.000 | **changes → a third label** | −0.001 | 0.002 | changes → donor's | 0.000 | changes |
| siblings (15+2, 10+7, B → 5+3, 7+11, A) | 0.000 | **0.657** | 0.005 | 0.004 | changes 2nd token | −0.001 | 0.693 |
| deep (14+10, B → 15+11, A) | 0.000 | −0.002 | −0.001 | 0.000 | 0.000 (both `UNKNOWN`) | 0.000 | 0.000 |

- (ii) Blocks 1, 3 and 4 of `DONE` have |e| < 0.05 in **5/5** families.
- (iii) The control (the label's block-1 row) changes the answer in **4/4**.
- (i) "Keeps the answer with e ≥ 0.25" holds in **2/5** (nested, siblings). It fails in delegate and chain because the
  effect is *stronger* than predicted: the `DONE` row alone changes the answer. It fails in deep, where both runs
  relay the same `UNKNOWN`. That prediction was mis-specified, and there is nothing to relay.
- *Exploratory, not pre-registered.*
  - The effect is carried by the **value** (V only: e 0.69–1.06; K only: ≤ 0.11).
  - With a donor whose answer is the *same* (the same task with operands swapped), the `DONE` row does nothing:
    |e| ≤ 0.002 in delegate, nested and siblings. Chain has no such donor among the held-out tasks.

*Verdict:* the core of H1 replicates. Within its last microticks, the root reads the returned result from **two**
rows:

- the copied label's block-1 row (the known up-path);
- the **block-2 value row of the copied `DONE` token** that follows it.

Forcing the second alone moves the margin by 65–106 % and, in two of four families, changes the answer. The strict
"kept" clause of the prediction does not hold.

**H3: the book needs key and value together.** Block-4 rows of every `BOOK` / `+`:

| family (CONFIRM) | K only | V only | K + V |
|---|---|---|---|
| leaf | kept (e 0.09) | kept (−0.04) | our sum, donor's book |
| delegate | kept (0.01) | kept (0.01) | our sum, donor's book |
| nested | **changes: donor's book** | **changes: donor's book** | our sum, donor's book |
| chain | kept (0.00) | kept (0.01) | our sum, donor's book |
| siblings | kept (0.03) | kept (0.00) | our sum, donor's book (both tokens) |

*Verdict:*

- K+V moves the book in 5/5, confirming the book path on new tasks.
- "Neither alone" holds in 4/5 and **fails in nested**, where either alone moves the book.
- Whether the key, the value or both carry the book depends on the context. H3 is not a general mechanism.

**H4: siblings read the second result at block 2.** On the CONFIRM siblings pair, the second result's block-2 row
keeps the answer with e = 0.74. Its block-1 row changes the second token (the known path). The first result's rows:
block 2 e = 0.01, block 1 changes the first token. **Prediction failed.** Weaker statement: the second result's
block-2 row carries a large share of the margin, like `DONE`'s in H1.

**H5: the book of a leaf is redundant across rows.** On the CONFIRM chain, block-1 softmax and block-4 K over the
second leaf have no effect at all (e = 0.000). Block-4 qkv decides with the `BOOK` row alone, which is the known
single-row book path. **Prediction failed.** The SCREEN chain's redundancy is specific to that task.

## 6. Verdict

**Not a null result, and a modest one.** The screen was run over every gate group and state carrier, with no site
chosen by hand. 915 of its 944 localized sites match the story that was written down before it. The screen also
rediscovered that story's main split on its own: block-2 and skill units move the sum, block-4 units move the book.
It produced four leads the story does not contain:

| lead (SCREEN) | CONFIRM | status |
|---|---|---|
| the root's `DONE` block-2 row carries the returned result (H1) | the effect replicates in 4/4 families where the answers differ, block 2 only, V only, and vanishes with a same-answer donor; the "answer kept" clause fails (it changes the answer in 2/4) | **confirmed, with the stated exception** |
| block-4 book needs K and V jointly (H3) | 4/5; fails in nested | context-dependent, not general |
| siblings' second result read at block 2 (H4) | margin share (e = 0.74), not decisive | prediction failed |
| book redundant across a leaf's rows (H5) | not replicated | prediction failed |

*Why the earlier trace missed H1.* The single-carrier trace of reglu_lens.md §7 zeroed `DONE`'s cache row in
`nested(1 + 9)` and saw no change, so it listed that row as "not a carrier". Zeroing removes the second copy, and the
first copy still decides. Resampling puts a *conflicting* result into it, and then the answer forward is pulled
toward it, enough to change the token in delegate and chain. The relay is invisible to zero-ablation and visible to
resample-ablation. That is a property of the method as much as of the model.

*What is not shown:*

- what exactly `DONE`'s block-2 value encodes, or how `DONE`'s forward builds it (presumably by attending to the
  label);
- why the two copies weigh differently across families;
- whether the relay generalizes beyond these tasks.

The joint dependencies found (§3: sum × book pairs, block-4 K × V) are what the known bilinear combination
predicts, but neither a single-carrier trace nor single-unit patching would have shown them.

## 7. Limits

- **One trained model, one seed.** One SCREEN task and one CONFIRM task per family, each with one donor, chosen by a
  seeded rule. The hypotheses were formed on one pair and tested on one other; "4/4 families" is four tasks.
- **Resampling within a family** cannot see anything equal across its tasks: structure, control flow, positions.
  The control registers are exact no-ops for this reason, not because they don't matter. Deep tests only operand
  and book content.
- **Granularity.** Units are gate groups × phase and whole state ports; sites are positions, entries or (block,
  position) rows. "Explained" means consistent with the rule table at this granularity. The table is coarse; for
  example, "book written into a question" names a behaviour whose mechanism was never traced.
- **Caps and ties.** Localization covered the top 40 non-carrier high-effect units per family. In families with
  more ties, the state units fell outside that cap (`not_localized`). Nine bisections of the clock's token choice
  were truncated.
- **Compute.** The screen took about 7 h of wall time on the shared Mac, two niced processes at a time, more than
  planned. Because of that, the full CONFIRM rescreen was dropped (§2).
