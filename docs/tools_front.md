# A front net for the compiled tools: shared parsing, grammar and a result registry

An exploration (prototype, measurements, recommendation). The merged model carries 17 compiled tool nets
([tfs_tools.md](tfs_tools.md), [tools_unified.md](tools_unified.md)), each a spec, a circuit on `toolnet.tern`, silence
theorems and a readout. Every one of them re-implements the same preliminaries in its own heads: the latest marker and
call, the user turn, the spans of the other tools and whether the position is quoted text, the digit runs of the
question and of the latest result. The arbiter that decides which net owns the next token is the host readout
(`tfs/tools.py` `arbitrate`: priority order, reserved-token masks), not the weights. The question here: **one compiled
front net in front of all of them**, owning (a) the parsing, published once, (b) the protocol grammar (which tool's call
is open, result spans open / closed, quoted text dead), (c) policy where it is generic, (d) a **result registry**
(result j of the turn, its numbers, quoted or not), with the tool nets shrinking to what only they know.

| part | file |
|---|---|
| the front net: turns, spans, quoting, calls, digit runs, numbers, the registry; protocol theorems | `examples/wire/front_net.tern` |
| the spec (the published wires as a function of the stream), declarations, embedding, export, the toolset entry, the consumer runner | `tfs/front.py` |
| the echo re-expressed on it (the echo's tokens and spec, 4 heads instead of 16) | `examples/wire/echo_front_net.tern`, `tfs/front.py` `EchoFrontTool` |
| tests: net == spec at every position of random multi-tool sessions, the registry, quoted calls dead, echo_front == echo bit for bit, decoders, a merged toy | `tests/test_tfs_front.py` |

```sh
uv run python -m tern examples/wire/front_net.tern V K J G QUOTES T HASBIND HASCTX [OUT]   # theorems, stats, export
uv run python -m tern examples/wire/echo_front_net.tern LO V G [OUT]
uv run pytest -q tests/test_tfs_front.py
uv run python -m tfs.merge RUN/step_N OUT/step_N --tools front,echo_front      # (instead of echo; an exploration:
                                                                                #  nothing is merged with it by default)
```

## The interface: what the front net publishes

The front net has **no tokens and forces nothing** (code and fire are constant 0: to the composition it is a tool
that never fires, `FrontTool`, priority −10 so that it is stepped first). Its output is a set of **named wires**
(`toolnet.name`), one value per position, that a consumer net imports as features `F_<name>`: the runner
(`tfs/front.py` `FrontCircuit`) fills them at every position from the front net's wires, so the consumer's heads read
them at any position the way they read token flags. In a merged model these are the residual stream's: the front
net's levels run first and the consumers' levels after them. Published at every position (`PUBLISHED(decl)`):

| group | wires | meaning |
|---|---|---|
| turns | `u`, `en`, `in_user` | the latest `<\|user\|>` / `<\|end\|>`, inside a user turn |
| spans | per group g: `lop{g}` `lcl{g}` `lbr{g}` `sp{g}`; `inside` (= `dead`), `in_span`, `o_star`, `c_star`, `closed` | the latest open / close / break of every declared result-span group (the echo's own first, then every tool's `Span`), in the span; a quoting span is open (copied text: a file read back, a page, an answer); any span; the latest open / close of any group; the latest result is closed |
| calls | `call_open`, `call_pos`, `active{t}` | a destination tool's call is open (the latest *live* opener after the latest live closer; live: not inside quoted text); which tool's |
| bind | `bind_b`, `bind_open` | the latest live `<\|bind\|>`; a skeleton is open (with a bind tool in the toolset) |
| numbers | `o`, `start`, `idx{k}`, `run{k}`; `us{k}` `uL{k}` `uv{k}`, `rs{k}` `rL{k}` `rv{k}`; `nu{k}` `nr{k}`, `nu_any` `nr_any` | the offset in a digit run, its first digit, the run's index after the anchor (the latest `<\|user\|>` or span open), per k the k-th number of the latest user turn (start, length, valid) and of the latest closed result; how many numbers each has |
| registry | `ridx{j}`, `qres` (+ `rs` / `rL` / `rv` at that position) | at a result close: it is the j-th result of the turn; the closed span is quoted (untrusted); the span's numbers |
| policy | `depth` | the conversation's depth (the latest ctx token's value; 0 without ctx tokens) |

**The compile-time contract.** A consumer's `build()` declares the features it imports by name
(`tok_feat(gr, "F_lop0")`); `tfs/front.py` checks at load that the consumer's span groups are the front's
(`EchoFrontTool.bind`), and the runner resolves every `F_` feature to the front net's wire of that name. Nothing in
`toolnet.tern` changed: imported wires are inputs of the consumer's circuit (depth 0 in it), the export lists them in
`feat.txt`, and the token table leaves their columns 0. The declaration (`front.json`) is gathered from the toolset as
the echo's and bind's are (`declare`: the span groups in bind's order, the destination tools' openers and closers, the
digit alphabets, the user-turn markers, the bind block, the ctx tokens), so the merge rebuilds the front net whenever
the toolset changes, as it rebuilds the echo and bind.

**The spec.** `front.Spec.view(toks)` gives every published wire at every position, written as the net computes it
(every quantity "the latest position with a flag", BOS when none, or an AND / comparison of such). The test checks
**every published wire against the spec at every position** of random sessions over the filesystem, the calculator,
the list tool, the echo and bind (user turns with numbers in either tool's digits, skeletons with every reference
kind, literal calls, files holding calls and skeletons read back, echoes): 6 sessions, 2,300 positions, 350 digit
runs, 45 registry entries, every wire equal. The echo on the front net equals the echo's own net bit for bit (fire,
code and every internal wire) on 6 more sessions, and meets the composite spec in its own toolset; the incremental
decoders equal the forwards with the front decoder owned or shared; a tiny merged hybrid with `front,echo_front`
keeps the base logits bit for bit where nothing fires and the forced token the argmax by more than B. The compiled
program (ternc, ARM64) exports files byte-identical to the interpreter's.

## What a consumer looks like: the echo

`echo_net.tern` step 1 (per group the latest open, close and break: 3G heads) and its quoting test (`inside`, an OR
over the quoting groups) are gone from `echo_front_net.tern`; `lop{g}` / `lcl{g}` / `lbr{g}` and `inside` are imports.
What stays is what only the echo knows: the lead flag read at the span's start (`lead`), the result marker that
carries the span (`result_mark`), the latest `<|result|>` (`result`), the copy head (`echo_src`): **4 heads, 25
levels** against 16 heads, 26 levels, the same spec and tokens, the same theorems. The echo's silence theorems are
unchanged (`and_off`, `gated`, `not_fired`, `past_end`, `eq_bit`, `one_case`): they only need `F_inside` to be 0/1,
which the front proves (`and_bit`).

**What a bind consumer would look like** (not built; the accounting below is from `bind_net.tern`'s head list):
sections 1 and 2 of bind (`user`, `end`, 3G group heads, `notdig`, `start_m1`, `prev_start`, K−1 `idx_prev`,
`run_idx`, 2K number heads, `n_user`, `n_res`: **42 of its 57 heads**, about 45 of its 93 levels) are exactly the
front's parsing and numbers. Bind keeps the skeleton (`bind`, `go`, `closing`, `dead`, M slot heads, `at_bind`, `src`:
15 heads), reading `F_us{k}` etc. through its `at_bind` head as it reads its own today. A **result-j reference**
(`<|arg_r{j}_{k}|>` or a two-token `<|res_j|> <|arg_k|>`, for tools-sft's 10-call chains) is one more head: an
index-style head keyed on `F_ridx{j}` at the close positions (the registry's records), reading `F_rs{k}` / `F_rL{k}`
/ `F_rv{k}` and `F_qres` there, then the same expansion as `<|arg_rk|>`. The test `test_registry` shows the case
that motivates it: after sort (result 1), calc (result 2), an echo (3) and a file read (4), `<|arg_r1|>` today binds
the file's number (the latest result), while the registry has result 2's 520 under `ridx1` at its close. A quoted
result (`qres`) is one the policy can refuse to bind, or bind only into tools that quote.

**What moves out of each net** (from the exported nets' head names; the measured toolset is V0 = 70, the toy blocks):

| net | heads today | preliminaries the front replaces | stays |
|---|---|---|---|
| echo | 16 | 12 (3G group heads) | lead, result_mark, result, echo_src (4: built, measured) |
| bind | 57 | 42 (turns, groups, digit runs, numbers, counts) | the skeleton: bind, go, closing, dead, 8 slots, at_bind, src (15) |
| calc | 22 | 4 (last_mark, last_call, last_x, prev_x → `active{calc}`, `call_pos`) | the 16 operand slots, last_op, answer (18): the arithmetic |
| sort | 35 | 4 (last_mark, last_op, last_stray, prev_stray) | 31: the count heads, the lookups (the sorting) |
| spell | 24 | 4 (last_mark, last_call, last_in, last_x) | 20: the letter slots, the table |
| big | 36 | 4 (last_mark, last_op, last_call, last_nondig, nondig_prev) | 31: the digit-serial carries and division |
| vm | 17 | 3 (last_run, last_go, last_mk) | 14: fetch / registers / records |
| sha | 40 | 2 (last_call, last_nonbyte) | 38: the round reads |
| fs | 51 | 4 (last_mark, last_call, prev, last_end) | 47: files, lookups, copy (its own protocol: leave it) |
| json (mask) | 5 | 1 (region) | 4: the bracket stack |
| ask (3 parts) | 11 | 6 (ctx ×3, ans_done ×3 → `depth`, spans) | 5 |
| msg (3 parts) | 13 | 7 (ctx ×3, ans_done ×3, last_open) | 6 |
| fetch | 68 | 3 (last_mark, last_fetch, prev_mark) | 65: the 64 allowlist heads (policy, but the tool's own table) and the copy |
| fetch2 / fetch3 / dns / dictionary / find | not measured here (they need their configs: a resolver, compact pages, a dictionary) | | |

Across the 13 measured nets: 395 heads, of which about **96 (24%) are preliminaries** the front computes once. The
front costs **56 heads** in the measured toolset (G = 4 groups, T = 2 destinations, K = J = 8, bind on; 3 heads per
further span group and nothing per further destination: about 75 heads on the full 17-tool set with ~10 groups).
So on heads alone the front roughly breaks even on the whole set (saving ≈ 96 − 75 ≈ 20 heads, 5%), and **pays off
only where the preliminaries dominate: bind (−42), echo (−12), and any new reference-heavy tool** (a result-j
reference, a span reference, a template net for host tools: each would otherwise bring its own copy of the parsing).

### Depth, levels and decode cost

| | heads | levels | wires / ReGLUs |
|---|---|---|---|
| front (toy: G 4, T 2, K 8, J 8, bind) | 56 | 40 | 1,361 / 1,080 |
| echo today | 16 | 26 | 797 / 598 |
| echo on the front | 4 | 25 | 789 / 589 |
| bind today | 57 | 93 | 5,768 / 5,120 |
| bind on the front (estimate) | 15 + 1 (result j) | ≈ 48 after the front's | |

The front's 40 levels are the two bounded chains (the digit-run index `idx_k`: 2 levels per k; the result ordinal
`ridx_j`: 2 per j, in parallel) and the number heads after them. **Its published wires come out in stages**
(`measure_front.py`): the turn and group heads at level 1, `o` 3, `start` 6, `inside` / `in_span` 8, `call_pos` 10,
`call_open` / `o_star` 13, `active` / `bind_open` 14, `closed` 16, `idx_k` 17..31, `run_k` 33, the numbers 36..40.
A consumer that reads only the grammar (the echo: `inside` and the group heads) depends on **8 levels** of it, so the
echo's critical path goes from 26 to 8 + 25 = 33 levels; the arithmetic tools need `active` (14 levels) and would go
from 87 (calc) / 181 (sort) to about 95 / 190; bind needs the numbers (40) and goes from 93 to ≈ 88 (its own
preliminaries, ≈ 45 levels, were on its critical path). In a merged model where every block is a layer, "levels
added per forward pass" is the front's depth on the deepest consumer's path: **+7 for the echo, +8 for calc / sort,
≈ −5 for bind**; the front's 40 levels only matter whole if a consumer reads the numbers *and* every tool runs after
the whole front (a layer graft, not the stage-aware reading the runner does).

Decode cost on the numpy reference decoder (`tfs/net.py` `Decoder`, one position per step, 357-position session,
2 threads, `nice`; the nets alone, since the hybrid is unchanged; a d128 L4 toy hybrid step is 2.9 ms for scale):

| | ms / step |
|---|---|
| today: fs 4.04 + calc 2.37 + sort 4.71 + echo 1.24 + bind 4.55 | **16.9** |
| front 4.13 + echo_front 0.48 (echo: 1.24 → 0.48) | |
| with the front, echo adopted (fs, calc, sort, bind unchanged) | **20.3** (+3.4) |
| with the front, echo and bind adopted (bind's 42 preliminary heads removed: ≈ 4.55 → ≈ 1.3, extrapolated by heads) | ≈ **17.0** (break-even) |
| per net adopted after that (calc, sort, spell, big: ≈ 4 heads each) | ≈ −0.3 each |

The numpy runner's time is head-count bound (every head is a softmax over the cache), so the front is 4.1 ms on its
own and the echo's saving is 0.8 ms: **with the echo alone the front costs +3.4 ms/step; with bind it is neutral;
every further adopter is a small saving.** In the native runtime (the nets as one int64 tensor, Session2) the cost is
the levels on the critical path (above), not the head count.

## The grammar and the arbiter

What the host arbiter does today (`tfs/tools.py` `arbitrate`, `bump`), and where each rule can live:

| rule today (host readout) | in the weights with the front |
|---|---|
| the first firing tool in priority order wins (the echo −3, copies −1, fs 0, bind 0.7, calc 1, ..., ask / msg last) | each consumer ANDs its fire with the phase bit that says the position is its own: `inside` for the copying tools, `live` (= `RES` AND NOT `inside`) for the echo, `bind_open` for bind, `active{t}` for a destination; at most one phase bit is set by construction (the copier owns quoted text; a call is open or a skeleton is, not both: the skeleton's closer is the call's opener) |
| a quoted call (a stored text holding `<\|calc_eq\|>`, read back) is not run: the filesystem fires first | `inside` = 1: `call_open` is 0 (its openers are not live), so the calculator's phase bit is 0 wherever the copier's is 1 (`test_quoted_call_dead`); no priority needed |
| reserved tokens are B · nb lower where nothing fires | unchanged (the readout's mask M; it needs no decision) |
| `<\|bind\|>` must be followed by a call; nothing fires after a result closes | `bind_open` dies at the first non-skeleton token (the `dead` head) and ends at the closer; `closed` = 1 and `call_open` = 0 after a close: a destination's phase bit is 0 there |
| masks (json, ask_mask, msg_mask, find_mask) off wherever a forcing tool fires | unchanged, or gated by `call_open` / `inside` |

So the composition reduces to a **sum**: with the phase bits exclusive, `Σ code_i` and `Σ fire_i` are the owner's,
and `arbitrate` becomes a check rather than a decision. The prototype keeps the host arbiter (the echo_front tests
run through it unchanged); moving the rule into each consumer is one AND per case bit, done as each tool adopts the
front. **Policy** that is generic moves with it: `inside` (quoted text is dead for every tool at once, where today
every copying tool quotes in its own way: `<|ask_q|>`, `<|msg_q|>`, fs's priority), `depth` (ask's and msg's limit
compare against one wire instead of each carrying its own ctx head), and the registry's `qres` (a result that was
copied from elsewhere, for bind to refuse or to quote). Allowlists (fetch's 64 URL heads, msg's peer indices,
dns's public check) are the tools' own tables and stay in their nets: the front has nothing to publish about them
beyond `active{t}`.

**Silence, restructured.** One protocol theorem set in the front (`and_bit`: every published bit is 0/1;
`quoted_dead`: inside quoted text the live flags are 0; `consumer_off`: a consumer's case bit, an AND with a phase
bit, is 0 where the phase bit is; `one_hot_chain`: the run and result indices are one-hots), and per tool only what
its own cases need (the echo: the six theorems it had; bind: `one_case` and `past_end`). The per-tool theorems no
longer each re-prove "where the latest marker is not mine every case is 0": that is `consumer_off` once, with the
phase bit from the front. The proof count stays about the same (4 + the tools' own), but the proofs about *the
stream* are in one file and the tools' are about *their arithmetic*.

## Failure modes

- **A single point of failure.** A wrong front wire breaks every consumer at once, where today a tool's bug is its
  own. What makes it acceptable: the front has a complete spec (every published wire, not just the forced token) and
  is checked wire for wire at every position of multi-tool sessions; its theorems are about the protocol only; its
  size is a fraction of the nets it replaces; and the equivalence test (echo == echo_front bit for bit) is the
  pattern for every adoption: the old net stays as the oracle until the new one matches it on the same streams.
- **Coupling of declarations.** The front's groups must be the consumers' (checked at load) and the merge must
  export the front whenever any tool's spans or alphabets change (it already re-exports the echo and bind for the
  same reason; `Toolset.export` exports every tool).
- **Depth for shallow consumers.** A tool that reads a deep wire (the numbers, level 36+) pays the front's depth even
  if it computed its own preliminaries in fewer levels; the stage table above says which wires are cheap.
- **Bounded chains.** K numbers and J results per turn are compile-time bounds (K = J = 8); past them the index
  one-hots are 0 and the spec says so (the same limit as bind's today; a spec/net mismatch of bind itself past K
  numbers was found while writing the generator and reported to the bind work).
- **The runner's sharing.** In the reference decoder the consumer's decoder uses the front's decoder when it was made
  just before it (tfs/model.py makes them in priority order) and otherwise steps its own (correct, twice the cost);
  the native runtime would place the front's wires once.

## Actors

Deferred (tabled with the actor line). The front net is per context: everything it publishes is a function of
the context's tokens, so each actor's forward has its own front state with no change; how a child's answer or a
peer's message enters the registry (as quoted results, `qres`), and the host runtime's boundary (suspension,
tickets, signatures, delivery, scheduling stay in the runtime; the front only recognises the tokens it injects) are
for that work.

## Migration

1. **This PR**: the front net and its spec, the echo on it, the tests; `front` and `echo_front` as tool kinds in
   `tfs/tools.py` (additive: two KINDS entries and one import), nothing merged with them by default; the existing
   echo and bind nets untouched (the bind work continues in `tfs/bind.py`).
2. **bind on the front** (`bind_front`, the first real payoff): bind's sections 1 and 2 replaced by imports, the
   result-j reference added on the registry (`ridx{j}`), its spec extended with the new reference and a quoted-result
   rule; equivalence with `bind_net.tern` on the M2 sessions, then `tooleval data --bind` and the chain families
   with 10 calls. Decode cost returns to today's; the bind net drops from 57 to ≈ 16 heads.
3. **The arbiter into the weights**: each adopted consumer ANDs its case bits with its phase bit; `arbitrate` stays
   as an assertion (at most one fire) rather than a priority decision; the merged tests check it.
4. **Calc, sort, spell, big, vm** adopt lazily (4 heads each, +8 levels: low payoff; only when a net is touched for
   another reason). **fs, sha, fetch\*, dns, dictionary, find**: leave as they are (their preliminaries are 2-4 heads
   of 40-68, and their protocols are their own).
5. If the native runtime (Session2) places the nets as one tensor, place the front's stages so that the group and
   quoting wires (levels 1-8) are available to every net at its first level: then the echo's and the arithmetic tools'
   critical paths are unchanged and only the number consumers follow the whole front.

## Recommendation

**Build it, in the order above, and judge it by bind.** The measurements say the front is not a general size win:
the preliminaries are a quarter of the heads across the nets and the front costs about three quarters of that, so
on heads it is roughly neutral over the whole set and a cost (+3.4 ms/step on the numpy decoder, +7 levels) if only
the echo adopts it. It is a clear win for the tools whose work *is* the parsing: bind (57 → 16 heads), the echo
(16 → 4), and every reference the unified call protocol still needs (result j, span and word references, the
template net for host tools), which would otherwise each re-implement the digit runs and the span groups. The
registry is the piece tools-sft needs for 10-call chains, and it only makes sense shared. The grammar and the
arbiter moving into the weights is a correctness gain (one `inside` instead of three quoting mechanisms and a
priority order) at no cost once the front exists. So: land the front with the echo (done here), build `bind_front`
with result-j references next and measure it on the chain families, move the arbiter rules into the adopted
consumers, and leave the arithmetic and I/O tools alone unless they are rebuilt anyway.
