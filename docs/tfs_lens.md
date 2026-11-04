# tfs as ground truth for the lens tools

The filesystem of [tfs](tfs.md) gives the interpretability tools of `lens/` something they rarely get: answers that
are known. This page reports two benchmarks built on it (`tfs/lensbench.py`, tests `tests/test_tfs_lens.py`):

1. **Learned behaviour with known causes.** The tool-tuned toy model copies a call's path from the user's question,
   copies the answer from the `<|fs_data|>` response, and picks read / write / list from the question's wording. We
   know where each copied token came from. The lens tools run on the hybrid and are scored against those sources and
   against an ablation ground truth.
2. **A fully known circuit.** The net beside the model (`examples/wire/fs_net.tern`) is a hand-built circuit: 19 named
   hard-attention heads with known rules and 15 named case wires. The head survey runs on its heads, a frozen
   linearization of it (what an attribution graph assumes) is compared with knockouts, and a net-aware logit split
   (logit = base + bump) shows what base-only tools miss.

```sh
uv run python -m tfs.lensbench RUN/step_N --only hybrid --sessions 10 --seed 1 --patch-every 4 --out build/tfs_lens/hybrid_s1.json
uv run python -m tfs.lensbench RUN/step_N --only hybrid --sessions 10 --seed 2 --patch-every 4 --out build/tfs_lens/hybrid_s2.json
uv run python -m tfs.lensbench --merge build/tfs_lens/hybrid_s1.json build/tfs_lens/hybrid_s2.json --out build/tfs_lens/hybrid.json
uv run python -m tfs.lensbench RUN/step_N --only net --net-sessions 30 --out build/tfs_lens/net.json   # + decompose_stats
uv run pytest -q tests/test_tfs_lens.py
```

Each hybrid run took ~25 min on one loaded core (the ablation ground truth is one forward per position per probe),
the net run ~13 min. The model is the toy run of [tfs.md](tfs.md#a-toy-run): `build/tfs_toy2/tuned` (d128, 4
layers, 4 heads, the 256-token word-level tokenizer, 100% on `tfs.evaluate`). Its last step is there only as
`resume_01465`, which was copied to a step directory with the merged checkpoint's `tfs/`. Sessions are drawn as `tfs/sft.py` draws them, with other
seeds than its training data. Everything runs on the numpy engine (`LENS_ENGINE=numpy`) on a CPU.

**Summary.** On the toy model (340 probes), the tools mostly find the copy sources. The DLA-chosen head's
attention points at the true source for 95-100% of path, write-text and listing copies and 84% of answer copies.
The embedding attribution's top position is the source for 100% of path copies. The model predicts 339 of
the 340 targets. One "known" cause was wrong: the choice of read vs write does not come from the verb ("remember",
"what is"). Replacing the verb changes the call 17% of the time. The ablation points at the question's final "." or
"?" (52 of 82 probes), and attribution's top position agrees with the ablation's on 82%. Head-level agreement is
weaker. DLA's top head is the ablation's top head 80-89% of the time for answer and write-text copies, and only
30-38% for path copies, where the head that hurts most when ablated is an upstream layer-0 head, not the head that
moves the token. The head survey calls all 16 hybrid heads "opaque".

On the net, which is fully known, the survey gives the right rule to 4 of the 19 heads on 64-token windows (5 on
160-token windows), although every head is a hard rule. It calls 11 "opaque" and misnames 3 content heads as
recency heads. The frozen linearization finds 43% of the positions that matter and 55% of the heads
that matter, with no false positives on positions. What it misses is exactly the query-key routing: which file a path
names, which position a head reads. Knockouts recover it. Following the hard attention gives a copy's source, but
not why that source was chosen.

## 1. The toy model: copies and decisions with known sources

### Probes

A probe is one position of a transcript. Its target is the next token, and its true sources are earlier positions
fixed by construction (`lensbench.probes`):

| kind | the model predicts | true source |
|---|---|---|
| `kind` | `<\|fs_read\|>` / `<\|fs_write\|>` / `<\|fs_list\|>` after `<\|assistant\|>` | the cue word of the question: "is" (what is ...), "remember", "do you know" |
| `path_read`, `path_write` | a path token of the call | that word in the current question |
| `text_write` | a token of a write's text | that word in the question ("remember my pet is max") |
| `answer` | a token of the answer after `<\|fs_done\|> your X is` | that token in the `<\|fs_data\|>` response |
| `list_copy` | a path word in "i know color , mom pet ." | that word in the `<\|fs_item_k\|>` response |

The copied words often occur elsewhere in the context too, in earlier turns, stubs and calls. A tool that scores
"tokens equal to the target" would not find the right position.

**Ground truth (ablation).** For each earlier position j, the token at j is replaced by a random ordinary word that
is not in the context, and the drop in log p(target) is measured (`ablation_effects`, one forward per position).
`truth_top_src` says whether the largest drop is at a true source. `truth_src_flip` says whether replacing the
sources changes the model's prediction.

**Tools** (scored per probe, positions 1..pos, BOS excluded):

- `attribution`: lens/attribution.py's direct effects of the embedding nodes on logit(target) - mean logit, through
  frozen attention and the residual stream. No transcoders were trained, so every FFN is in the error nodes.
- `attn_sum`: the probe's attention row summed over all layers and heads.
- `attn_dla_head`: the attention row of the head that direct logit attribution (lens/dla.py) ranks first for the
  target. This is how a user would chain the two tools.
- `attn_abl_head`: the row of the head whose zero ablation hurts most (an oracle choice of head).

For each tool: `top_src` (its top position is a true source), `top_truth` (its top position is the ablation's),
`mass_src` (the share of its |score| on the sources) and rho (Spearman correlation with the ablation's drops).

Heads: lens/dla.py per head, and activation patching (lens/patching.py `patch_sweep`, its head map) with the
corrupted run's sources replaced, are each compared with per-head zero ablation (`head_ablation`): the top heads
agree, the top head is among the ablation's top 2, and rho over the 16 heads.

### Results

340 probes in 20 sessions (`--seed 1` and `--seed 2`, 10 sessions each, merged). Activation patching ran on every
4th probe (86). The model predicts the target at 339 of 340 probes, and one listing word is wrong. Scores are means
over probes:

| | kind | path_read | path_write | text_write | answer | list_copy | all |
|---|---|---|---|---|---|---|---|
| probes | 82 | 46 | 42 | 62 | 50 | 58 | 340 |
| **ground truth** | | | | | | | |
| ablation's top position is a true source | 0.20 | 0.80 | 0.81 | 0.66 | 0.66 | 0.95 | 0.64 |
| ablation's drop mass on the sources | 0.19 | 0.71 | 0.70 | 0.62 | 0.53 | 0.77 | 0.55 |
| replacing the sources flips the prediction | 0.17 | 0.74 | 0.81 | 1.00 | 1.00 | 0.95 | 0.73 |
| **attribution graph (embedding nodes)** | | | | | | | |
| top position is a true source | 0.21 | 1.00 | 1.00 | 0.82 | 0.88 | 0.98 | 0.76 |
| top position = the ablation's top | 0.82 | 0.80 | 0.81 | 0.48 | 0.54 | 0.93 | 0.73 |
| \|score\| mass on the sources | 0.10 | 0.48 | 0.48 | 0.39 | 0.39 | 0.35 | 0.34 |
| rho with the ablation | 0.20 | 0.06 | 0.10 | 0.09 | 0.09 | 0.12 | 0.12 |
| **attention, summed over heads** | | | | | | | |
| top position is a true source | 0.21 | 0.96 | 0.88 | 0.74 | 0.78 | 0.81 | 0.68 |
| top position = the ablation's top | 0.80 | 0.78 | 0.76 | 0.40 | 0.44 | 0.76 | 0.66 |
| mass on the sources | 0.09 | 0.19 | 0.19 | 0.13 | 0.13 | 0.21 | 0.15 |
| **attention of DLA's top head** | | | | | | | |
| top position is a true source | 0.21 | 0.98 | 0.95 | 1.00 | 0.84 | 0.98 | 0.77 |
| top position = the ablation's top | 0.33 | 0.78 | 0.81 | 0.66 | 0.50 | 0.95 | 0.64 |
| mass on the sources | 0.20 | 0.98 | 0.93 | 1.00 | 0.84 | 0.96 | 0.76 |
| **attention of the ablation's top head** (an oracle choice) | | | | | | | |
| top position is a true source | 0.21 | 0.37 | 0.36 | 1.00 | 1.00 | 0.34 | 0.53 |
| **heads: DLA vs per-head ablation** | | | | | | | |
| same top head | 0.38 | 0.30 | 0.38 | 0.89 | 0.80 | 0.36 | 0.52 |
| DLA's top head in the ablation's top 2 | 0.98 | 0.76 | 0.79 | 1.00 | 1.00 | 0.66 | 0.88 |
| rho over the 16 heads | 0.45 | 0.47 | 0.38 | 0.30 | 0.28 | 0.41 | 0.38 |
| **heads: activation patching vs per-head ablation** (86 probes) | | | | | | | |
| same top head | 0.19 | 0.29 | 0.27 | 0.76 | 0.92 | 0.41 | 0.48 |
| patching's top head in the ablation's top 2 | 0.43 | 0.71 | 0.73 | 1.00 | 1.00 | 0.65 | 0.73 |

The top heads by kind (counts over probes):

| kind | per-head ablation | DLA | patching | residual patching: where the information is |
|---|---|---|---|---|
| path_read / path_write | L0h3 (41), L3h3 (23), L3h2 (11) | L1h3 (29), L1h0 (30), L3h3 (23) | L1h0 (11), L3h3 (4) | at the source through L0, at the probe from L1 (0.61-0.76 restored) |
| text_write / answer | L2h2 (73), L3h0 (27), L2h1 (12) | L2h2 (80), L3h0 (19), L3h1 (8) | L2h2 (20), L3h0 (9) | at the source through L1, at the probe from L2 (0.62-0.76) |
| list_copy | L0h0 (28), L3h3 (14) | L3h2 (24), L3h3 (21) | L3h3 (7), L1h0 (5) | spread: the source keeps 0.59 at L2 |
| kind | L1h3 (38), L3h1 (27), L0h0 (13) | L3h1 (65), L2h2 (17) | L2h0 (7), L3h1 (5) | at the question through L1, at the probe from L2 |

The residual-stream patching columns give, for each layer's residual, the restored logit-difference fraction at the
source position against the probe position. Its top position is the source for 95% of probes after layer 0, 77%
after layer 1, 30% after layer 2 and 0% after layer 3.

**What the tools got right.** For the copies, the tools agree with the construction and with each other. The
attention of the head that DLA ranks first lands on the source token (0.84-1.00, almost all its mass there), even
when the same word appears earlier in the context. The embedding attribution's top position is the source for every
path copy. Residual patching places the move in one layer (L1 for paths, L2 for text and answers), and the movers
DLA names sit in those layers (L1h0 / L1h3, L2h2). For text and answer copies everything lines up. L2h2 is the
ablation's, DLA's and patching's top head, and its attention points at the source. It is this model's copy head.

**What the construction got wrong.** The `kind` probes assumed the call kind comes from the question's verb. It does
not. Replacing the cue words ("remember", "is", "do you know") with random words leaves the call unchanged 83% of
the time. The largest single
drop is at the question's final "." or "?" for 52 of the 82 probes. The model keys on statement vs question, and the
verbs are redundant. Attribution (0.82) and summed attention (0.80) find the same position as the ablation, so the
tools recovered a shortcut that the "known cause" missed. A planted behaviour is only ground truth where it is
planted. A learned decision on top of it has to be checked by ablation.

**Where the tools disagree.** For path copies the head whose ablation hurts most is L0h3, a layer-0 head, and its
attention points at the source only 37% of the time. DLA and patching name the layer-1 movers instead (L1h0, L1h3).
Ablation measures total effect, so a head that builds something the mover needs can matter more than the mover
itself. What L0h3 builds was not identified here. DLA measures the direct write. Both are correct about different
questions. "The most important head" is not "the head that moves the token", and the copy benchmark shows how
often they differ (62-70% of path probes). Per-position correlation with the ablation is low everywhere (rho
0.06-0.4). The tools agree on the top position but not on the long tail of small effects. The attribution graph has
no transcoders, so the FFNs are error nodes, and it sees only attention and residual paths.

**The head survey on the hybrid.** lens/head_survey.py on 40 windows of 128 tokens of tool-use sessions labels all 16
heads "opaque". Their best rule fidelities are 0.08-0.32, and the copy head L2h2 gets 0.19. The survey's rules (sink,
prev, self, offset, same-token, induction, token set) are query-independent or exact-repeat rules. A copy by content
from the question (find "color" after "my") is none of these, and a head that does that at a few positions and
something diffuse elsewhere is "opaque" by construction. The survey is no help in finding the copy circuit here.

## 2. The net: a fully known circuit

The net (tfs/net.py) runs on the same sessions, mounted files included. `lensbench.net_run` is `Net.forward` with
the attention probabilities recorded and head outputs that can be zeroed. It equals `Net.forward` wire for wire.

### The head survey on the net's heads

(These numbers are for the net before delete, with 19 heads and the 106-token layout on `build/tfs_toy2`. The net now
has 32 more heads, `live0` .. `live31`, each a latest-event read with rule "set" in `NET_RULES` (tfs.md "The net").
The old toy checkpoint needs `tfs.merge` to upgrade it before lensbench can run on it again.)

`lensbench.NetModel` presents the 19 heads to lens/head_survey.py as 19 layers of one head each. The survey ran on
48 windows of 64 tokens, the first 64 tokens of sessions without mounted files, so that every key is in the context.
Every head is a hard read through the model's integer softmax: sharp99 (the share of queries whose top key has at
least 0.99 of the mass) is 0.98 to 1.00 for all 19 heads. The survey should be able to call every head a rule. Its
vocabulary has words for some of the rules (prev, set) and none for others:

| head | true rule (fs_net.tern) | survey label (T = 64) | fid | label at T = 160 | right? |
|---|---|---|---|---|---|
| prev | the previous position | rule:prev | 1.00 | rule:prev | yes |
| last_text, last_end | latest `<\|fs_text\|>` / `<\|fs_end\|>` (BOS when none) | rule:set {that token} | 1.00 | rule:set | yes |
| last_new | latest `<\|fs_new_k\|>` | rule:set {new_0} | 0.97 | rule:set {new_0, new_1, new_2} | yes (its set grows with the data) |
| last_call | latest call marker | opaque | 0.89 | rule:set {read, write} | at T = 160 only; `<\|fs_list\|>` is never in its set |
| last_mark | latest special marker (~20 kinds) | opaque | 0.82 | opaque | no: the set of 16 cannot cover it at the coverage threshold |
| lookup_read | the record whose path equals the call's path (BOS when none) | rule:sink | 0.99 | rule:sink | as a pattern: it reads BOS except at a read's end |
| lookup_write | the same, for the write being parsed | rule:set {new_0} | 0.96 | rule:set {new_0..2} | no: content match taken for recency |
| item_path | latest new-file ack of the file being listed | rule:set {new_0} | 0.97 | opaque (0.83) | no at T = 64; opaque once the windows hold several files |
| last_write | latest ack of the file a read found | rule:set {new_0} | 0.98 | opaque (0.83) | the same |
| slot0..slot7 | the position i + 1 after the latest call marker | opaque | 0.10-0.31 | opaque | hard but unnamed: no rule relative to a marker |
| copy | the source x + 1 + (t - d) of the text being copied | opaque | 0.18 | opaque | hard but unnamed |

Five heads get the right rule: prev, last_text, last_end and last_new, plus last_call at T = 160. lookup_read gets
the right attention pattern, "sink", for the wrong reason: a content match that fails at almost every query. Three content
heads (lookup_write, item_path, last_write) are labelled "rule:set {`<|fs_new_0|>`}" on short windows. On those
windows the latest new-file record is usually the only record, so recency and the content match coincide. On longer
windows two of them fall to "opaque". lookup_write keeps the wrong label, since the record it matches is usually the
latest. The label depends on the data distribution as much as on the head, and the survey cannot tell "attends to the
latest X" from "attends to the X that matches". The 9 position-relative heads are 98-100% hard and come out "opaque",
the same label as a head with no structure at all. `sharp99` is the only field that tells them apart.

**A bug found on the way.** On 64-token windows, lookup_read was first labelled `rule:offset-63` with fidelity 1.0.
The offset rule's k was chosen by the share of hits over the queries q >= k. For k = 63 that is one query per window,
and position 0 is q - 63 there. A head on position 0 (99.4% of queries) therefore won as an offset head. The fix
(lens/head_survey.py) picks the k with the most hits. The test `test_mostly_sink_is_not_a_far_offset` in
tests/test_head_survey.py plants the case.

### Linearization (what attribution graphs assume) vs knockouts

At 183 positions where the net forces a token (30 sessions, at most one position per case wire per session; every
case that occurred), the ground truth is computed by knockouts (`net_knockouts`). A position matters if replacing its
token with a random word changes what the net forces. A head matters if zeroing its output everywhere does. The
estimate is the net linearized at its trace with every attention pattern and every ReGLU gate frozen
(`net_attribution`: d(l · relu(g)) = relu(g) dl + l [g > 0] dg). These are an attribution graph's assumptions. The
gradient of the forced token's bump goes back to the token-feature wires (|grad × input| > 0 means "the position
matters") and to the heads' outputs (|grad × output| > 0).

| case (what is forced) | n | positions that matter (ko) | found by the linearization | recall | precision | heads that matter | found | recall | precision | heads missed most |
|---|---|---|---|---|---|---|---|---|---|---|
| d_copy (a copied text token) | 22 | 6.9 | 1.3 | 0.19 | 1.00 | 7.1 | 2.0 | 0.28 | 1.00 | last_write, last_end, last_text (22), lookup_read, slot0, last_call (12) |
| d_done | 22 | 4.5 | 1.3 | 0.29 | 1.00 | 5.4 | 2.0 | 0.37 | 1.00 | last_write, last_end, last_text |
| r_data (`<\|fs_data\|>`) | 22 | 7.5 | 3.0 | 0.40 | 1.00 | 6.3 | 3.7 | 0.59 | 1.00 | slot0, last_text (22) |
| r_none | 5 | 2.0 | 2.0 | 1.00 | 1.00 | 3.0 | 2.6 | 0.87 | 1.00 | last_call |
| w_new (`<\|fs_new_k\|>`) | 29 | 3.6 | 3.0 | 0.83 | 1.00 | 4.0 | 3.8 | 0.83 | 0.87 | last_new (17) |
| w_ok (`<\|fs_ok_k\|>`) | 12 | 9.2 | 4.0 | 0.44 | 1.00 | 6.4 | 4.6 | 0.71 | 1.00 | slot0 (12), slot1 |
| l_first (`<\|fs_item_0\|>`) | 19 | 2.3 | 2.0 | 0.86 | 1.00 | 4.0 | 2.0 | 0.50 | 1.00 | last_call, last_new (19) |
| i_tok (a listed path token) | 19 | 5.0 | 2.0 | 0.40 | 1.00 | 5.0 | 4.9 | 0.98 | 1.00 | last_call (2) |
| i_next | 13 | 4.5 | 1.9 | 0.42 | 1.00 | 5.0 | 1.9 | 0.39 | 1.00 | item_path, last_call, last_text (13) |
| i_done | 19 | 3.6 | 1.0 | 0.28 | 1.00 | 4.0 | 1.0 | 0.25 | 1.00 | item_path, last_call, last_text (19) |
| l_empty | 1 | 2.0 | 2.0 | 1.00 | 1.00 | 3.0 | 2.0 | 0.67 | 1.00 | last_call |
| **all** | **183** | **5.0** | **2.1** | **0.43** | **1.00** | **5.1** | **2.9** | **0.55** | **0.97** | last_text 94, last_call 87, slot0 51, last_new 49, last_write 40, last_end 40 |

The linearization never names a position that does not matter (precision 1.00). It names a head that does not
matter only in w_new: last_call is on the value path there, but redundant. It misses more than half of what matters,
and the pattern is clean. For a copied text token it finds the token being copied and the copy head (and last_mark's
flag), and nothing else. It misses the read's path in the call, the record that matched it, the lookup that found the
file, the head that found that file's latest write, and the `<|fs_end|>` that carried the source position. All of
these act through queries and keys: they decide *which* position a head reads, not what it reads there. With the
patterns frozen their gradient is zero. Every head in the "missed" column is a routing head (latest-marker heads whose
read position supplies a query, the path slots that form the lookup's query, the lookups themselves). The same
blindness holds for the hybrid's attribution graphs (`lens/attribution.py` freezes attention the same way). On the
net it can be measured exactly: 57% of the causal positions and 45% of the causal heads are invisible to a
frozen-attention graph.

Following the hard attention recovers part of the routing. At every d_copy position the copy head's read names the
source: 7 of the 22 are in the context, and replacing that token changes the forced token at all 7. The other 15 are
a mounted file's virtual block, paged in from disk. The read cannot say why that position was chosen. Recovering that
needs the query-key path: knockouts, or patching of q / k.

### The net-aware logit split

`lensbench.decompose(hy, net, ids, pos)` splits a merged model's logit into the hybrid's part (with lens/dla.py's
largest components) and the net's bump B·R[target]·[code, nb (1 - fire)]. It names the active case wire and lists
the heads whose knockout changes the forced token. Over 20 sessions (`decompose_stats`, 2,539 positions):

| | |
|---|---|
| forced positions | 308; the active case wire is the one the forced token's kind names at all 308 |
| the base model alone ranks the forced token first | 2 of 308 |
| the bump's share of the forced token's lead over the runner-up | median 1.00, min 0.98 |
| silent positions where the bump is 0 on all 261 tokens the model writes | 2,231 of 2,231 |

At a forced position the base model's logits say almost nothing about the token chosen. lens/dla.py on the hybrid
explains a logit that is ~10 nats behind (`lead_base` ≈ -8 to -11 in the examples) while the bump carries the
choice by 512 nats. A lens session on a merged model without this split attributes the forced tokens to the wrong
model. Where the net is silent the split is exact, and the hybrid's tools apply unchanged.

## Which angle yields more

The net (angle 2) yields more, and more reliable, results. Its ground truth is exact, so every number is a
property of the tool and not of a guess about the model. It produced three concrete results: the frozen-attention
blindness to query-key routing, measured (57% of the causal positions, 45% of the causal heads); the survey's
vocabulary gaps and its distribution-dependent mislabels; and a bug in the survey, fixed. Angle 1 confirms that the
tools work on clean copy circuits (DLA plus attention find the source token 84-100% of the time), and it shows the
limit of "known causes" in a learned model: one of the three planted causes turned out to be a shortcut. That is a
finding about the model, and the tools found it before we did. As a benchmark, angle 1 needs ablations to check its
own labels, while angle 2's labels are free and exact. Turning angle 2 into a benchmark for the hybrid's own tools
needs the circuit planted inside the hybrid's residual stream (below).

## What is left

- **Transcoders.** The attribution graphs here have every FFN in their error nodes. Training lens/dictionaries.py
  transcoders on the toy (d128, cheap) would test feature-level graphs against the same probes.
- **Planting the circuit inside the hybrid.** The net is still a separate block with its own residual stream. A small
  planted circuit in the hybrid's own format (the wire_patch approach, docs/wire_patch.md) would let every hybrid tool
  (patching, DLA, the inspector) be scored against an exactly known mechanism in the same residual stream. That was
  not built here.
- **Query-key attribution.** Both benchmarks point at the same gap: tools that freeze attention miss routing. A
  QK-path attribution (gradients through the scores, or patching q / k per head) is the natural next tool, and the
  net is a ready benchmark for it. The knockout ground truth is already there (`net_knockouts`).
- **A real checkpoint.** All numbers are on the toy model, which learned a tiny grammar. A trained d768 hybrid with
  the tfs SFT may use more distributed mechanisms, and its numbers may differ.
