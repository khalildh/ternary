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
uv run python -m tfs.lensbench RUN/step_N --only hybrid --sessions 12 --seed 1 --out build/tfs_lens/hybrid_s1.json
uv run python -m tfs.lensbench RUN/step_N --only net --net-sessions 30 --out build/tfs_lens/net.json
uv run pytest -q tests/test_tfs_lens.py
```

The model is the toy run of [tfs.md](tfs.md#a-toy-run): `build/tfs_toy2/tuned` (d128, 4 layers, 4 heads, the
256-token word-level tokenizer, 100% on `tfs.evaluate`). Sessions are drawn as `tfs/sft.py` draws them, with other
seeds than its training data. Everything runs on the numpy engine (`LENS_ENGINE=numpy`) on a CPU.

**Summary.** HYBRID_SUMMARY

On the net, which is fully known, the survey labels 7 of the 19 heads correctly. It calls 8 hard, rule-following heads
"opaque" and misnames 4 more. The frozen linearization finds 43% of the positions that matter and 55% of the heads
that matter, with no false positives on positions. What it misses is exactly the query-key routing: which file a path
names, which position a head reads. Knockouts and following the hard attention recover that.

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

HYBRID_TABLE

HYBRID_NOTES

## 2. The net: a fully known circuit

The net (tfs/net.py) runs on the same sessions, mounted files included. `lensbench.net_run` is `Net.forward` with
the attention probabilities recorded and head outputs that can be zeroed. It equals `Net.forward` wire for wire.

### The head survey on the net's heads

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

7 heads (prev, last_text, last_end, last_new, and last_call at T = 160) get the right rule. lookup_read gets the right
attention pattern, "sink", for the wrong reason: a content match that fails at almost every query. Three content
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

ANGLE_JUDGEMENT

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
