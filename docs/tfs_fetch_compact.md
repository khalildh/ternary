# Fetch compaction: compact pages, KV eviction, delegated browsing

[Fetch v3](tfs_fetch3.md) reads a page one position per raw byte: the request block (~90 positions), the head (~40),
and every byte of the body, markup included, stay in the context. A two-hop question on the toy site is ~1,100
positions, of which the model needs ~60 (the page's words and its link numbers). This page makes the browser cheaper
in context in two ways:

1. **Page compaction + KV eviction.** After a page is parsed, the net forces a *compact page block*: the page's URL,
   its link table with the links **resolved**, and its clean text. Follows and the navigation mask read the table, not
   the raw bytes. Then the runtime **evicts** the raw region (request, head, body bytes, parse-state tokens) from every
   net's KV cache and from the base model's. The base model sees only the call and the compact block.
2. **Delegating browsing to self-calls** ([tfs_ask.md](tfs_ask.md)): the model wraps a browsing sub-task in
   `<|ask1|> … <|ask_end|>`; the fetching happens in a fresh sub-conversation, and only the answer comes back, copied
   exactly by the ask net.

| part | file |
|---|---|
| the net: v3's with `compact` (the block, rank by binary lifting, the table-based follow and mask) | `examples/wire/fetch3_net.tern` (PAGE argument `1024c`) |
| the spec (`Spec` / `MaskSpec` with `Layout(compact=True)`), the tool config `compact`, the echo span | `tfs/fetch3.py` |
| eviction in the nets' decoders (`Decoder.evict`, the check mode) | `tfs/net.py` |
| eviction in the merged decoder (the region, the base model's truncate-and-refeed, `forced`, `kv()`) | `tfs/model.py` (`decoder(evict=True, check=...)`) |
| a v3 block grown in place (`--fetch-compact`) | `tfs/merge.py` |
| the self-call runtime's tail answers (`Asker(tail=True, max_reply=, evict=)`) | `tfs/ask_rt.py` |
| the eviction check, pages per session, SFT data (the base model's view), scoring direct / delegated | `tfs/fetch_compact.py` |
| the fuzz (the compact block's reads checked exact) | `tfs/fetch3_fuzz.py` |
| tests | `tests/test_tfs_fetch_compact.py` |

```sh
uv run python -m tfs.merge RUN3/step_N OUT/step_N --tools ask --fetch-compact --check 3   # grow v3, add the self-call
uv run python -m tfs.fetch3_fuzz NET_DIR --sessions 12 --mask MASK_DIR    # a compact net (layout.json says so)
uv run python -m tfs.fetch3_fuzz NET_DIR --mask MASK_DIR --adversary 4
uv run python -m tfs.fetch_compact check OUT/step_N --n 2                 # eviction vs none, through the merged model
uv run python -m tfs.fetch_compact pages OUT/step_N [--no-evict]          # pages per session, KV, ms / step
uv run python -m tfs.fetch_compact data --step OUT/step_N --out DATA --fs FS_DATA
uv run python -m tfs.fetch_compact score TUNED/step_N --mode direct|delegate --turns 1|3
```

## The compact page block

After a body ends with `<|fetch_done|>` (the marker before it is `<|h_hend|>`, `<|h_chunk|>` or `<|next|>`: a page
that was read to its end), the net forces

```text
<|fetch_done|> <|pc_url|> URL <|pc_links|> <|ln_1|> URL_1 <|ln_2|> URL_2 .. <|ln_n|> URL_n <|pc_text|> TEXT <|pc_end|>
```

- **URL**: the page's URL, its fragment dropped (the latest request's URL source: the call, a follow's forced call,
  or the last redirect's Location), in v2's URL-character tokens.
- **The link table**: for k = 1 .. n (the page's links), `<|ln_k|>` then link k's URL **resolved** (absolute, `/root`,
  `relative` against the page's URL: v3's follow rule, computed once, from the raw bytes, while they are still there).
- **TEXT**: the page's text tokens in order: TEXT bytes, dictionary words, the inline link markers `<|ln_k|>` ("[k]"),
  headings. Exactly the tokens of the raw region whose parse state was text; the parse-state tokens (`<|s_tag|>`,
  `<|s_hdq|>`, `<|h_skip|>`, ..) are not in it.

The four markers are reserved (only forced) and come after v3's 81 tokens (`tfs/fetch3.py CNAMES`; the block is
S = 85). A page that does not end in `<|fetch_done|>` (a 404, a cut, a refused encoding, a page paused at a page
break) gets no block, is not evicted, and has no followable links (below).

```text
<|fetch|> https://wx.test/ <|fetch_end|>                                   the model
[<|h_tls|> wx.test:443 <|h_req|> GET / HTTP/1.1 .. <|h_send|> ·····<|h_hend|> ··· w e a t h e [weather] ··· <|fetch_done|>]
                                                                           forced, then evicted (~1,000 positions)
<|pc_url|> https://wx.test/ <|pc_links|> [1] https://wx.test/c/08/paris .. [7] https://wx.test/more/d0
<|pc_text|> \n# weather \n[1] paris \n[2] rome .. [7] list \n <|pc_end|>     forced, kept (~250 positions)
<|follow|> <|ln_7|>                                                        the model
<|fetch|> https://wx.test/more/d0 <|fetch_end|>                            forced: link 7 copied from the table
```

### Why the text can be copied without counting

v2's page says a compacted text "would need a prefix count, which hard attention cannot do exactly". The copy at
index j of TEXT needs the raw position of the page's j-th text token: its *rank*. The net computes every text
token's rank where the token is, causally, by **binary lifting** over a predecessor pointer, with abs heads only:

- P0(q) = the latest text token of the page before q (a `latest` head read at q − 1), or h (the page's `<|h_hend|>`)
  if there is none. P0(h) = h, so every chain stops at h.
- P_{k+1}(q) = P_k(P_k(q)): an abs head at the target P_k(q) reads P_k there, and the target's base-32 digits with it
  (so only P0 is ever split into digits). 13 heads: P1 .. P13.
- rank(q) = the most steps from q that stay after h, greedily from 2^13 down: an abs head at the current target
  reads P_k there; if P_k > h, take the 2^k steps (rank += 2^k, the target moves). 14 heads. A page holds fewer than
  2^14 text tokens (a tape holds at most 16,381 bytes).
- The copy at index j: one head whose keys are the page's text tokens, matched on (rank, the page's h) digit by digit
  as an abs head matches a position (−C Σ (digit differences)², a flag of 2^37 for text keys): the unique key of rank
  j on the page of h wins by ≥ 2^21. It reads the key token's code bits; the output is that code, gated by the copy
  case (as the self-call's copy is).

The count is never accumulated along the context; each rank is a fixed-depth function of the raw region (28 abs
heads deep), so it fits the nets' no-recurrence rule. The page's text count m is the latest text token's rank + 1.

### Follows and the mask read the table

- **Follow** (`<|follow|> <|ln_k|>`): an index head finds the latest *table* `<|ln_k|>` (keys: link tokens whose
  latest marker is `<|pc_links|>`); it must be after the latest `<|h_hend|>` (the current page), else
  `<|fetch_err|>`. The entry carries its position and URL length; each forced character is one abs head read of the
  table's character token. So after the block nothing about a follow reads the raw region.
- **The mask**: the allowed link numbers after `<|follow|>` are 1 .. n with n the current table's count (the latest
  table `<|ln_k|>` after the latest `<|h_hend|>`), `<|follow|>` denied while it is 0.

**The navigation guarantee is unchanged** ([tfs_fetch3.md](tfs_fetch3.md) "The navigation guarantee"): a request is
for (1) a start point written in a call (the trie mask, untouched), (2) the resolution of link k of the latest page,
or (3) a redirect's Location (≤ 3). (2) is now "link k of the latest page's table", and the table is a fixed function
of the page's bytes and URL, forced by the net (forced tokens beat every mask); the model chooses only k. What
changes is a narrowing: a page that did not end in `<|fetch_done|>` has no table, so its links cannot be followed
(before, a page cut by a cap or paused at a page break could be followed from its raw links; with compaction the
model writes `<|next|>` to the end first). Measured below with the leaking decoder.

## Eviction

The **region** of a compact block (`tfs/model.py` `FSDecoder._compaction`, `tfs/fetch_compact.py regions`): the
positions after the call's `<|fetch_end|>` up to the `<|fetch_done|>` before `<|pc_url|>`, that a tool forced. The
model's own tokens inside it (a `<|next|>` at a page break) are never evicted. Redirects are inside it (all the
request blocks and heads of the chain). At the step that feeds `<|pc_end|>`:

- **every net's decoder** (`tfs/net.py Decoder.evict`) drops the region's rows from every head's keys and values and
  frees their wire columns, **except fetch v3's marker tokens** (`<|h_tls|>`, `<|h_req|>`, `<|h_send|>`,
  `<|h_hend|>`, `<|h_chunk|>`, redirects, `<|h_more|>`, `<|fetch_cut|>`, `<|fetch_done|>`: a few per page): the
  latest-marker heads read them (the current page's `<|h_hend|>` is what "the latest page" means);
- **the base model** forgets the whole region, markers included: its cache is truncated to the region's start and the
  kept tokens after it (the block) are fed again at consecutive positions of its own. So the base model's context is
  the conversation with every raw region removed, at contiguous positions: the view the SFT data is made of
  (`base_view`). The re-feed costs the block's length once per page.

**Position numbers are still consumed.** The nets address the context by absolute position (abs heads read
`pos − 1`, `VB + pos − D`, a computed target; `latest` heads compare positions), so after an eviction the next
position is still `len(context)`, and the nets' position budget (TREAL = 16,384) is spent by raw regions as before.
Eviction saves memory and attention cost (the caches hold fewer rows, every head attends over fewer keys), and lets
the base model see only the compact page, which also spends its window (the toy's trained T = 1,280) only on kept
tokens.

### Why it is safe: nothing reads the region again

After `<|pc_end|>` the latest marker is `<|pc_end|>` or a later one, so every phase that reads the region is off for
good: the request (`ph_req`), the head (`ph_head`), the body (`ph_body`: the HTML machine, framing, links, ranks),
paging (`ph_more`, `<|next|>` needs the latest marker to be the page's `<|fetch_cut|>`), the block's own phases
(`ph_pcu`, `ph_pcl`, `ph_pct` belong to this block). Every case bit is an AND with one of these phase bits (the
silence theorems' structure), so the heads that would read the region still run, but their reads are multiplied by
0. What stays live after the block: the latest-marker heads (markers are kept), the follow (the table, kept), the
mask (the table and `<|h_hend|>`, kept), the calls' verdict (the model's call characters, after the region), v2 and
v1 (silent after `<|fetch_done|>`, their latest marker is a done until the next call), the other tools (their own
tokens; the echo's latest result marker is `<|pc_end|>`). That is the argument; it is not a theorem in the weights.

**What establishes it, measured** (two checks, both run):

1. *The check mode* (`Decoder.check`, `decoder(evict=True, check=True)`): the evicted rows are kept aside, and at
   every later step the position is computed twice, with the live rows and with the evicted rows put back into every
   head; the outputs (code, fire, notfire, a mask's deny bits and active) must be equal, else `AssertionError`.
   `ev_hits` counts the head reads whose result the evicted rows would change: those are the "dead" reads above.
2. *The differential run*: the same transcript through a decoder with eviction and one without, every tool's
   (code, fire) and mask compared at every position (`tfs.fetch_compact check`, `test_net_eviction`,
   `test_merged_eviction`). (1) is local to a position (the later positions' cached rows are the evicting run's); (2)
   covers the whole run.

**What changes, precisely.** At every position the tools' outputs (forced codes, fire bits, masks) are identical
with and without eviction, so the forced tokens are the spec's in both and every logit the tools set is the same.
The base model's logits are identical up to the first eviction and differ after it, by design: it attends over
another context (the compact view). So at forced positions the token is the same (a forced token leads by ≥ 2B
minus the base range); at the model's own positions its choice may differ, and that is the model the SFT trains.

## The echo after a fetch

The compact text is fetch v3's **echo span** (`Fetch3Tool.echo_spans`: opens `<|pc_text|>`, closes `<|pc_end|>`,
quoting): with the echo merged ([tfs_echo.md](tfs_echo.md)), `<|result|>` after a page copies its text, and the
`<|pc_end|>` that ends the block is the latest result marker. (Before, fetch v2 / v3 and DNS declared no span and
`<|result|>` after a fetch was `<|result_none|>`; without compaction it still is.) The mask companion declares none.

## Delegated browsing

`tfs/ask_rt.py Asker(tail=True, max_reply=3000, evict=True)`: the fresh depth-1 conversation browses with its own
decoder (eviction on), and the answer paged back is **the words after its last forced token** (its final sentence),
not its calls and blocks (which, copied, would be `<|ask_q|>` placeholders and cut at the 128-token answer cap).
`max_reply` caps the sub-conversation's reply in positions, forced ones included; the budget's token count also
counts the sub-conversation's forced positions (a token it steps through that no copy forced), so a browsing call
needs a budget of thousands of tokens. Depth and budget: the ask net still answers a depth-2 conversation's call with
`<|ask_deep|>`, and the runtime refuses past the budget (measured below).

```text
<|user|> what is the weather in berlin ? <|end|>
<|assistant|> <|ask1|> what is the weather in berlin ? <|ask_end|> [<|ask_ans1|> the web says berlin is foggy and mild . <|ask_done1|>] <|end|>
  (the depth-1 conversation: <|ask_ctx1|> <|user|> what is the weather in berlin ? <|end|> <|assistant|> <|fetch|> ..
   the compact blocks .. the web says berlin is foggy and mild . <|end|>)
```

MEASUREMENTS

## Another use: SHA-256's round tokens

The SHA-256 tool ([wire_sha256.md](wire_sha256.md)) forces 816 round tokens per 64-byte block (the message schedule
and the compression rounds as tokens, state in token identity again), plus 34 for the digest. They are the same
kind of region as a page's raw bytes: scratch rows the net needs while it computes and the model never needs to see.
Once a block's rows are past and only what the next block and the digest read is left, the rest could be evicted from
the caches and from the base model's view by the same mechanism, with the same check (which later reads would hit
the region; the check mode answers it per position). Not implemented there (that tool is other work in progress);
the decoder side (`Decoder.evict`, the check mode) is generic and would be reused as it is.

## Limits

- Only a page that ends in `<|fetch_done|>` is compacted. Failed, cut and paused pages stay raw, and their links
  cannot be followed (the narrowing above).
- The link table is most of the block on link-heavy pages (each entry is its full URL: the toy index's 7 links are
  ~180 of its ~250 positions). Relative URLs or a shared prefix would be shorter but the follow would need the
  resolution again.
- The rank costs 28 abs heads and their levels (the compact net: 142 heads, 125 levels, against 108 / 119 without).
- The nets' positions are consumed by raw regions (TREAL = 16,384 for the nets): compaction does not make the nets'
  budget longer, only the caches and the base model's context smaller.
- The base model re-feeds the block at each eviction (its cache from the region's start); a page paused at a page
  break and read on keeps its raw segments in the base model until its end.
- Pre-existing bug fixed here: in fetch3_net.tern the directory of a relative link (the last `/` before any `?`)
  counted every `?` of the URL, also those after the slash (a list was passed to a wire and grown afterwards:
  wire.tern keeps the term list it is given, so a list must not be pushed to after it is read). A relative link on a
  page whose URL had a query resolved against the origin root plus `/`; the spec was right. Regression:
  `test_relative_link_under_a_query`.
- DNS-in-the-net calls are not compacted specially: the region starts after the `<|fetch_end|>` of DNS's forced copy
  of the call, so the DNS exchange before it stays.
