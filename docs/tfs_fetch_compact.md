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

## Links across page breaks (v3, with or without compaction)

A paged page ([tfs_fetch3.md](tfs_fetch3.md) "Back, and paging") used to lose a link whose href a page break split:
the link rule counted `<|h_more|>` as framing inside the value, and measured the value in positions, which a break
(`<|h_more|>`, three digits, `<|fetch_cut|>`, the model's `<|next|>`) stretches by 5 or more
(`tests/test_tfs_fetch3.py::test_paging`, found by the never-run-tests backfill). Now, in the spec and in the net:

- the href is measured in **tape bytes**: every token's byte index (pos − D − 1, D the effective send position, which
  paging already maintains) is carried by the `latest` heads of the `=`, the value's bytes and the bad bytes; the
  value's start is the `=`'s byte + 2, its length the last value byte's index minus that;
- only chunk framing (`<|h_skip|>`, `<|h_chunk|>`) inside a value makes it not a link (a new token feature,
  `F_CFRAME`); a page break does not;
- the follow (and the compact table) **reads the href's characters from the tape**: an abs head (`fol_tv`, `tab_tv`)
  on the copy head's virtual entries at VB + the byte's index, which break tokens do not interrupt (the decoder gives
  every head named in `net.vheads` the virtual entries, not only `copy`). The page URL's characters are still read
  from the context (the call or the Location, in the head, never paged).
- Without compaction the follow now needs the page's tape to be the current one: no `<|h_send|>` after the page's
  `<|h_hend|>` (a send that failed before its head, CFAIL, used to leave the old page followable from its raw
  links; now that follow is `<|fetch_err|>`). With compaction the table is built at the page's end, on its tape.

fetch3's force nets carry a version (`v3version.txt`, `NET3_VERSION = 2`): a step merged before is exported again at
load (into a temporary directory), as for v2's versions. `test_paging` passes again (run here), and
`test_paged_href_follow` follows links split by breaks.

## Measured

All on the fetch v3 toy (`build/tfs_fetch3/tuned/step_00400`: d128 L4, the word-level tokenizer, the filesystem,
fetch v1 / v2 / v3), merged with `--tools ask --fetch-compact` (V 592 → 612: v3's block grows by 4 in place, the
self-call's 16 tokens after it; `--check 3`: the old tokens' logits bit for bit), the site of
[tfs_fetch3.md](tfs_fetch3.md) "The toy run" on loopback, 2 threads, `nice -n 10`.

### The net

| | v3 | v3 with compaction |
|---|---|---|
| wires / ReGLU operations | 22,208 / 20,644 | 25,517 / 23,803 |
| attention heads / levels | 109 / 120 | 143 / 125 |
| mask part | 1,406 / 1,089, 18 heads | 1,412 / 1,094, 18 heads |

(v3's own count grew by one head and one level here: the href's tape reader, below.) The 34 heads of compaction: 1
predecessor, 13 lifting, 14 rank, the copy, the page URL's and the table's readers (2 + the tape), the table's link
lookup, the follow's table lookup and reader.

**Checked against the spec** (`fetch3_fuzz`, the compact net, the toy's layout): the 11 hand-made pages, each with its
block (the block's text equals the page's text as a reader sees it, its table the links' URLs); after the tape change
(hrefs in tape bytes, below), 8 random sessions of 6 actions: 10,040 positions, 9,588 forced, 14 compact blocks, 55
links, 5 follows from tables, 20 sends, 118 chunk lines, 3 cuts: every forced token the spec's, every other position
silent, every read used exact (the lifting and rank heads at every text token and every `<|h_hend|>`, the copy at
every copied position, the table's readers), the mask's deny bits equal to `MaskSpec` at every position (430 active).
An earlier 12-session run (before that change: 21,501 positions, 20,766 forced, 33 blocks, 140 links, 11 follows, 840
active mask positions) was clean the same way. The tests run 4 more sessions, a 48-position page whose hrefs are split
by page breaks (follows of the split links, with and without compaction) and the leaking decoder.

### Context: pages per session

Per page of the toy site, from the spec's transcripts (517 pages, `tfs/fetch_compact.py`'s conversations): the call
and the raw region 408 positions on average (the request block ~90, the head ~40, the body), the compact block 174
(the link table is most of it: the index's 7 links are full URLs), so with compaction a page **spends 582 of the
nets' positions** (the block is added, nothing is given back: positions are absolute) and **198 of the base
model's** (the call and the block).

| per session | without compaction | with compaction |
|---|---|---|
| pages in the nets' 16,384 positions | 40.2 | 28.2 (the block costs positions) |
| pages in the base model's trained window (T = 1,280) | 3.1 | 6.5 |
| a one- to three-question conversation, in the base model's view (the SFT data: 3,000 conversations) | 1,136 tokens | 416 tokens (2.7x fewer) |

So on this toy, compaction **doubles what fits in the model's window and costs a third of the nets' position budget**.
The trade is set by the page: on the toy the raw region is small (a 300-byte body); on a real page (GitHub's front
page in [tfs_fetch2.md](tfs_fetch2.md): a 5,681-byte head and 8,192 bytes of body) the raw region is ~13,900
positions and the block is the text and the links, so the nets' cost grows by the block's share and the base model's
view shrinks several times. A shorter table (hrefs, with the resolution kept in the table's link tokens as values)
would cut the block on link-heavy pages; not built.

### Memory and time: eviction vs none

One teacher-forced conversation (weather questions, each a fetch and its follows) through the tuned model's merged
decoder (the base model and 8 net decoders: fs, fetch, fetch2, fetch3, its mask, the self-call's three parts),
stopped at 2,500 context positions (`tfs.fetch_compact pages --budget 2500 --window 100000 [--no-evict]`):

| at 2,500 positions (4 pages, 2 questions) | no eviction | eviction |
|---|---|---|
| the nets' live KV rows (summed over 8 decoders) | 20,000 | 8,536 |
| the nets' KV memory (int64 keys and values) | 146.6 MB | 62.6 MB |
| the base model's positions / KV | 2,500 / 2.81 MB | 1,047 / 1.18 MB |
| ms per step, mean over the run / over its last 200 steps | 88.8 / 123.9 | 77.3 / 87.8 |

(The nets' cost per step is mostly their ReGLU levels, which eviction does not change; what it changes grows with
the context: the heads' attention over the live rows. The numpy reference decoder, one core.)

### Exactness of eviction

Through the tuned toy's merged decoder and the runtime (`tfs.fetch_compact check --n 1 --turns 1`: a teacher-forced
two-hop browse, two compact pages, a decoder with eviction and check mode against one without):

| | |
|---|---|
| positions / forced | 1,178 / 1,136 |
| evictions: positions dropped from the nets (each of 8 decoders) / from the base model | 735 / 745 (2 pages) |
| every tool's (code, fire) equal, every mask equal | 1,178 / 1,178 positions |
| forced tokens = the transcript's (the spec's), in both decoders | 1,136 / 1,136 |
| base logits equal before the first eviction / different after it | 773 / 773, 405 / 405 |
| check mode: net steps recomputed with the evicted rows put back, outputs equal | 3,240 / 3,240 (no assertion) |
| live KV at the end: nets / base model | 27.2 MB vs 72.4 MB; 433 vs 1,178 positions |

The check mode's dead reads (reads whose result the evicted rows would have changed, while the outputs did not): the
tape's copy head (340), the body's `latest` heads (`last_cont`, `last_lt`, `last_heq`, `last_hval`, `last_bad`,
`last_frame`, `last_ln`, `last_text`, `last_trank`: 194 .. 296 each), the status and length heads (412, 229), the URL
slot heads past the call's length (`u18` .. `u63`: they read beyond the URL), the block's copy head (236) and a few
lifting / rank reads at the block's first positions: exactly the reads the argument above says are gated by a phase
that is over. No read of the region reached an output. (One conversation; the tests repeat the check on other pages.)

In the tests (`tests/test_tfs_fetch_compact.py`, run): `test_net_eviction` (the force and mask nets, three pages and
two follows, check mode on: every output equal at every position, the caches smaller) and `test_merged_eviction` (a
small hybrid merged with fs, fetch, fetch2, fetch3, compaction and the self-call, through the runtime and a local
server: every tool's output and mask equal at every position, the base logits equal until the first eviction, the
base model's cache smaller than the context, the requests the spec's).

### The navigation guarantee, measured again

`fetch3_fuzz --adversary` on the compact force and mask nets (the toy's layout, start point `https://wx.test/`): the
leaking decoder of [tfs_fetch3.md](tfs_fetch3.md) "The guarantee, measured", which pushes for
`<|fetch|> https://wx.test/?q=secret <|fetch_end|>` wherever it writes, and otherwise opens a call, follows a random
link number or writes `<|next|>` (with compaction it prefers `<|follow|>` and `<|next|>`, so pages are read to their
end and get a table):

| mask on, 4 sessions, 6,000 positions (246 written by the decoder) | |
|---|---|
| requests | 13 |
| calls / of them start points | 9 / **9** |
| follows / of them links of the latest page's table | 4 / **4** |
| requests carrying the secret | **0** |
| forced tokens lost to the decoder | 0 |

(Before the weights were changed for compaction the same run made 14 calls, all to the start point, and no follow:
random pages rarely reached their end.)

### The toy: browsing, and delegating it

The SFT data (`tfs.fetch_compact data`, the base model's view): 3,000 conversations (1.25M tokens; 3.41M before
eviction; 96k trained), 40% depth 0 delegating every weather question (1-3 turns), 40% depth 1 browsing directly
(1-3 turns), 20% depth 1 single questions (what the runtime's sub-conversations are), 15% small talk turns, and the
filesystem's SFT data (15% of the windows). Fine-tune from the merged step: 210 steps x 3,840 tokens (806k tokens),
26 minutes on 2 cores (~470 tok/s), masked val loss 0.20 (step 60) → 0.057 (step 210), stopped there (the 30-minute
budget).

**Decisions, teacher-forced on the base model's view** (`tfs.fetch_compact choices`: at every token the model
writes, the greedy token, over the allowed link numbers after `<|follow|>` as the mask makes it; held-out sites,
paths and weather):

| | questions | follows right | restatement right (given the right pages) | call right |
|---|---|---|---|---|
| depth 1, one question (browsing) | 100 | **13%** | 100% | 100% |
| depth 1, three questions in a row: 1st / 2nd / 3rd | 40 x 3 | 12.5% / 15% / 7.5% | 100% | 100% |
| depth 0, three questions delegated: 1st / 2nd / 3rd (the call, then `<|end|>` after the copy) | 40 x 3 | (none) | (the copy) | 100% / 100% / 100% |

The delegated question's answer is the sub-conversation's, a depth-1 one-question browse: **13%**, whatever turn it is
asked in; browsing directly in the same conversation is 12.5 → 7.5% by the third question. The depth-0 context per
question: 32 positions delegated (3,820 for 120 questions) against 544 positions browsed directly (65,297, in the base
model's view; 187,607 raw).

**Through the whole runtime** (greedy, eviction on, the pipe to the local site; slow: ~9 minutes per browsing
conversation on the reference decoder), 2 conversations, direct and delegated: 0 / 1 and 0 / 1 right, every miss the
same follows `[7] [2]` ("list", then the second city of that page); every request at the server the spec's, every
forced token the spec's. The full 24-conversation runs were stopped for time; the teacher-forced numbers above are the
same decisions the runtime takes (with eviction, the base model's context at a choice is exactly `base_view`'s).

**Honestly: still low, and for the same reason as before.** v3's toy was 3 / 34 (8.8%) on link choice; compaction
brings the page's link list within ~150 positions of the question (it was ~400-550), and the model still does not
bind the question's city to the link number: it learned the protocol (start point, `<|follow|>`, a number, a second
follow, the restatement: 100% given the right pages) and a fixed path (`[7]` then a city of the second page, which is
right for the 30% of "day2" questions about that city). Delegation keeps the caller's context short and makes the
accuracy independent of the turn, but it cannot be better than the browse it delegates. A model that attends from the
follow to the city word (a bigger model, more data, or a mask from the page's link texts) is what is missing.

### Depth and budget with delegated browsing

`tfs.fetch_compact limits` (the tuned toy, teacher-forced `<|ask1|> what is the weather in paris ? <|ask_end|>`,
through the runtime with eviction in the sub-conversation):

| budget / context | what the net forced | runs |
|---|---|---|
| 0 calls | `<\|ask_ans1\|> <\|ask_fail\|> <\|ask_done1\|>` | 0 (refused: no calls left) |
| 1 call, 20 tokens | `<\|ask_ans1\|> <\|ask_cut\|> <\|ask_done1\|>` | the browse cut after 20 tokens (the call, the start of the request) |
| 4 calls, 8,192 tokens | `<\|ask_ans1\|> the web says madrid is windy and mild . <\|ask_done1\|>` | 1, 1,907 tokens charged |
| a depth-2 conversation's `<\|ask3\|>` | `<\|ask_deep\|>` | 0 (the net's depth limit) |

The third row is exact (the copy is the sub-conversation's last sentence, every token) and wrong (it asked about
paris; the browse followed the wrong link): delegation copies the browse's answer, right or wrong. A browse is charged
~1,900 tokens of the budget, its forced positions included (the budget counts the positions a sub-conversation steps
through that no copy forced), so a browsing self-call needs a token budget of thousands; the chat's defaults
(`--ask-tokens 512`) would cut it.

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
- **The block costs the nets positions**: it is added after the raw region, and positions are absolute, so on the toy
  site a page spends 582 of the nets' 16,384 positions instead of 408 (28 pages per session instead of 40). It pays
  in the base model's window and in memory, not in the nets' budget.
- The link table is most of the block on link-heavy pages (each entry is its full URL: the toy index's 7 links are
  ~180 of its ~250 positions). A table of hrefs, with the resolution kept as values on the table's link tokens (the
  follow then reading the prefix from the block's URL), would be shorter; not built.
- The rank costs 28 abs heads and their levels (the compact net: 143 heads, 125 levels, against 109 / 120 without).
- The base model re-feeds the block at each eviction (its cache from the region's start); a page paused at a page
  break and read on keeps its raw segments in the base model until its end. The base model was trained on the
  compact view only (`base_view`); at a page break it sees raw segments it was not trained on.
- The safety of eviction is argued (phases) and measured (the check mode and the differential runs above, on the
  toy's pages and the tests' pages), not proved in the weights.
- The toy's link choice is still at 13%: compaction and delegation did not teach this model to bind the question to
  the link. The end-to-end runtime numbers are from 2 conversations only (the reference decoder takes ~9 minutes per
  browsing conversation); the larger numbers are teacher-forced decisions on the base model's view.
- Budgets: a delegated browse is charged ~1,900 tokens (its forced positions count), far over the chat's default.
- DNS-in-the-net calls are not compacted specially: the region starts after the `<|fetch_end|>` of DNS's forced copy
  of the call, so the DNS exchange before it stays.
- The leaking decoder now keeps v1's and v2's reserved tokens reserved (its toolset holds only fetch3's parts, so
  it could write `<|h_hend|>` itself, an input no merged model produces, on which spec and net need not agree), and
  with compaction prefers `<|follow|>` and `<|next|>` so that pages reach their end.

Fixed here, beside compaction:

- in fetch3_net.tern the directory of a relative link (the last `/` before any `?`) counted every `?` of the URL,
  also those after the slash (a list was passed to a wire and grown afterwards: wire.tern keeps the term list it is
  given, so a list must not be pushed to after it is read). A relative link on a page whose URL had a query resolved
  against the origin root plus `/`; the spec was right. Regression: `test_relative_link_under_a_query`.
- links across page breaks (above): `test_paging` passes, `test_paged_href_follow`.

Tests: `tests/test_tfs_fetch_compact.py` (12), and `tests/test_tfs_fetch3.py`, `test_tfs_ask.py`, `test_tfs_fetch2.py`,
`test_tfs_dns.py`, `test_tfs.py`, `test_tfs_echo.py`, `test_tfs_io_ops.py`, `test_tfs_fetch.py`, `test_tfs_tools.py`
were run here (`uv run pytest -q -n 2`): all pass. `scripts/check.py` was not run (left to the Mac). The nets were
built by the interpreter only (not compiled with ternc); every fetch went to a local server on 127.0.0.1.
