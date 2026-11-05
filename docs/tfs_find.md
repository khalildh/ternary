# Find: a keyword search over the page, in the weights

With [fetch v3](tfs_fetch3.md) and [compaction](tfs_fetch_compact.md) the toy browses, but it chooses the wrong link:
in the fetch v3 toy run it followed the right link number in 3 of 34 held-out questions, always `[7]` then `[1]`. Choosing
link 17 of 40 means binding the question's word to a number hundreds of positions later; writing the word itself is
easy (as `<|result|>` was easier than retyping a result). The **find tool** turns the first into the second: the model
writes the keyword, a compiled net forces the matching links and passages of the latest compact page, and the follow
copies the found link (with the mask on, it can follow only the found links).

```text
<|find|> berlin <|find_end|>        the model (1 .. 4 keyword tokens)
<|fl_1|> <|ln_2|> b e r l i [berlin] <|find_done|>          forced: link entry 1, the link token, its label
<|follow|> <|ln_2|>                 the model; the mask allows only <|ln_2|>
```

| part | file |
|---|---|
| the net: the occurrence index by bounded chains, the lookups, the entries; the mask part; silence theorems | `examples/wire/find_net.tern` |
| the spec (`Spec`, `MaskSpec`), the layout, the quoting groups, the embedding, the tool entries | `tfs/find.py` |
| the fuzz (net vs spec, mask vs `MaskSpec`, eviction, the leaking chooser) | `tfs/find_fuzz.py` |
| the toy: SFT data, teacher-forced choices, the runtime score | `tfs/find_sft.py` |
| tests | `tests/test_tfs_find.py` |

```sh
uv run python -m tfs.merge RUN/step_N RUN-f/step_N --tools find,echo --check 3     # on a step with fetch v3 + compaction
uv run python -m tfs.find_fuzz --sessions 30 [--page 48]                           # net vs spec (builds the nets)
uv run python -m tfs.find_fuzz --adversary 6                                       # the guarantee with find
uv run python -m tfs.find_sft data --step RUN-f/step_N --out DATA --fs FS_DATA
uv run python -m tfs.find_sft choices STEP --n 100 [--plain]                       # teacher-forced link choice
uv run python -m tfs.find_sft score STEP --n 20 [--mode delegate] [--plain]       # greedy, through the runtime
```

## The call

| token | who |
|---|---|
| `<\|find\|>` `<\|find_end\|>` | the model |
| `<\|fl_1\|>` .. `<\|fl_4\|>` | forced: link entry j |
| `<\|fp_1\|>` .. `<\|fp_4\|>` | forced: passage entry j |
| `<\|find_done\|>` `<\|find_none\|>` `<\|find_err\|>` | forced |

```text
<|find|> K1 .. Km <|find_end|>  ->  ENTRY_1 .. ENTRY_n <|find_done|>      1 <= n <= N = 4 hits, by position
                                ->  <|find_none|>                         no hit, or no current compact page
                                ->  <|find_err|>                          m not in 1..4, a find token among the K,
                                                                          no <|find|> before the <|find_end|>
ENTRY = <|fl_j|> <|ln_k|> LABEL     a hit in link k's label: the text tokens after the inline <|ln_k|>, to the next
                                    line break, heading, link marker or the block's end, at most A = 12
      | <|fp_j|> PASSAGE            any other hit: from the start of its line (or of a word at most 16 tokens before
                                    the hit's end, or at most 32 before), to the end of the line, at most W = 40
```

**Where it searches: the latest compact page only.** The page is the one fetch v3's follow refers to (the latest
`<|h_hend|>`'s), and it must have a compact block (its `<|pc_end|>` after that `<|h_hend|>`): a find on a 404, a cut
page or a page paused at a page break is `<|find_none|>`, as a follow there is `<|fetch_err|>`. Searching older pages
would find links that cannot be followed; the model can fetch the page again.

**Matching.** The keyword is a token sequence of 1 to 4 tokens. A hit is a position of the page's text (the tokens
between `<|pc_text|>` and `<|pc_end|>`: TEXT bytes, dictionary words, link markers, headings) where the last m tokens
equal the keyword, compared on **folded ids**: an upper-case TEXT byte counts as its lower-case byte, every other token
as itself. Hits are deduplicated **per segment** (the text between two boundaries: a line break, a heading, a link
marker): only the first occurrence in a segment is a hit, so a label or a line that holds the word three times is one
entry. Hits are ordered by position; the first N = 4 are given.

What this means for the toy's word-level tokenizer: a dictionary word on a page is TEXT bytes for its first characters
and the **base-vocabulary id** of the word on its last character (fetch v2's rule, [tfs_fetch2.md](tfs_fetch2.md)), and
that id is the one the model writes for the word in its question. So a one-token keyword `berlin` matches every
`berlin` on the page, links and text alike. The dictionary is lower case (a-z, 0-9): a page's `Berlin` or `BERLIN` is
TEXT bytes only, with no word token, so the word keyword does not match it; the folding applies to TEXT bytes, so a
keyword spelled in TEXT bytes (`O S`) matches `os`, `OS` and `Os` alike (and the first bytes of `oslo`). A phrase of two
dictionary words is not one keyword here (on the page the words are separated by bytes and a space). The resolved URLs
of the link table are not searched: a word that is only in an href is not found (fuzzed: `find_fuzz.page` writes such
links).

**Not a request, not a channel.** The find reads only tokens already in the context (the compact block, which the
fetch v3 net forced from the page's bytes), forces copies of them and its own markers, and never makes a request:
fetch v3's follow reads its link **table** (link tokens whose latest fetch marker is `<|pc_links|>`), never the find's
copied `<|ln_k|>`, and nothing it forces is a fetch call (`<|follow|>` and `<|fetch|>` never occur in a page's text).

## Follow from a find, and the mask

The model follows a found link with fetch v3's own `<|follow|> <|ln_k|>` (the token after `<|fl_j|>`). The **mask
part** (`find_mask`, no tokens of its own, never fires) narrows it: right after `<|follow|>`, if the latest find (its
`<|find_end|>`) came after the latest `<|h_hend|>` (it searched the current page) and it gave link entries (an `<|fl_j|>`
followed by a link token), every link but the found ones is denied (B · nb lower). A find with no link entries leaves
the follow as it was. fetch v3's mask is untouched and still applies beside it; the merged readout denies a token that
either mask denies.

**The navigation guarantee is unchanged** ([tfs_fetch3.md](tfs_fetch3.md) "The navigation guarantee"): every request
is (1) a start point written in a call, (2) link k of the latest page's table, chosen by the model's `<|ln_k|>`, or
(3) a redirect (at most three). The find mask can only remove link numbers from (2), and the find forces nothing that
fetch v3 reads for a request. So the bytes sent are still a function of the start points, the responses and the
model's choices; with a find before the follow the choice is among the found links (fewer bits per request, not more).
Measured with the leaking chooser below. It is not a theorem in the weights (the silence theorems are): the rest is
the differential fuzz.

## The echo

The find declares an echo span ([tfs_echo.md](tfs_echo.md)): the latest entry, between an `<|fl_j|>` / `<|fp_j|>` and
`<|find_done|>` (breaks: `<|find|>`, `<|find_end|>`, `<|find_none|>`, `<|find_err|>`), quoted (page text). So after a
find, `<|result|>` copies its last entry: a found passage, or a found link's token and label.

```text
<|find|> berlin <|find_end|> [<|fp_1|> berlin <|fp_2|> berlin is foggy and mild . <|find_done|>]
the web says <|result|> [berlin is foggy and mild . <|result_end|>]
```

## Quoting

A find token copied by another tool is not the model's: a file read back holding a find call, an answer copied by the
self-call tool, an echo. Like the echo, the net is silent on a `<|find_end|>` or an entry marker inside a **quoting
group's** open span (the toolset's spans with `quotes`, and the echo's own `<|result|>` .. `<|result_end|>`), and after
it (the latest find marker is then a quoted one). The groups are gathered from the toolset at the merge
(`STEP/find/find.json`, beside the net: rebuilt whenever the toolset changes, as the echo is). Priority 4.4: after every
copying tool, before fetch v3.

## The net

`examples/wire/find_net.tern` on toolnet.tern. Hard attention can neither count along the context nor find "the first
match after x"; both are avoided by computing, **where each text token is** (while fetch v3 forces the compact block),
its occurrence index, bounded by N:

- per keyword length m, at text position q: **prev_m(q)** = the latest valid position before q with the same folded
  m tokens: one index head whose keys at j hold the m tokens ending at j − 1 (so a key at j ≤ q is strictly before
  q), each code bit ±MW (MW = 2^36: a mismatch costs 2 MW, more than any recency difference plus the 2^21 gap), gated
  to 0 unless all m are in the text; a BOS key scores MW below a full match, so with no match the head reads BOS,
  exactly;
- **first_m(q)** = the m-gram is valid and prev_m(q) is before q's segment (its latest boundary);
- **prevhit_m(q)** = the latest earlier first occurrence (the same head over keys gated by first_m at j − 1), and the
  chain prevhit, prevhit(prevhit), .. (N steps, abs heads, each reading the next pointer and its digits where the
  previous one points);
- **occ_m(q)** = how many of the N chain positions are on q's page (after its `<|pc_text|>`): exact for 0 .. N − 1.

At a `<|find_end|>` (and at each entry marker) hit j of the keyword is one index head per m: the query is the keyword's
folded codes (read at the `<|find_end|>` from its m positions before) and the one-hot of j (`OCCA` / `OCCB` features of
the marker token: the marker's own entry and the next one), the keys the text positions' m-grams and occurrence
one-hots gated by first_m, again with a BOS key just below a full match. The hit is on the current page when its
position is after the latest `<|pc_text|>`. Each hit carries what its entry needs: its position, its segment's
boundary (a link marker: a link entry, its number), the passage's start.

The entries are positional, with the state in the token (as fetch v3's parser): an entry marker `<|fl_j|>` /
`<|fp_j|>` carries j and the kind; at the marker the net computes the entry's source, end of hit, cap and the next
entry (exists, kind), and the latest marker carries them to offset i = p − f, where an abs head reads the source at
src + i: the copy, or at the first stop after the hit (a boundary for labels, a line end for passages) or at the cap,
the next marker or `<|find_done|>`.

For the toy (V = 628, 4 quoting groups): 1,535 wires, 1,018 ReGLU operations, 57 attention heads, 50 levels; the mask
part 1,142 wires, 970 ReGLU operations, 10 heads, 10 levels. Built in about 20 s by the interpreter.

**Silence.** Every case bit is an AND over 0/1 bits with a phase bit among its positive inputs: the token is
`<|find_end|>` (err, none, the first marker), or `eok` of the latest find marker, an AND with "that marker is an entry
marker" (copy, the next marker, done). Outside these, every case is 0 (`and_off`), the copied code bits are gated
(`gated`), code and fire are exactly 0 (`not_fired`); past an entry's cap, done and next need [i ≤ cap] (`past_cap`);
at most one case fires (`one_case`, `one_case_end`). The mask's deny bits are ANDs with [the token is `<|follow|>`].
Proved when the file loads.

**Scores in range.** An index head's score is at most ≈ 42 MW + 2^35 ≈ 2^41.4 units; the runner scales scores by
2^21 in int64 (`iscores`), so they stay below 2^63.

## Checked against the spec

- Hand-made pages (`tests/test_tfs_find.py`): link entries and their labels, a paragraph holding the keyword three
  times (one entry), the first N of seven lines, a word only in an href (`<|find_none|>`), folded TEXT bytes (`O S`
  matching `oslo`, `OSLO`, `Oslo`), no page yet, a 404 as the current page, malformed calls (empty, five tokens, a find
  token inside, a stray `<|find_end|>`), find tokens inside a quoting span: the spec's answers as written, the net
  exactly the spec at every position, every read exact.
- Random sessions (`find_fuzz.run`: fetch v3's random HTML and pages built for find: keywords repeated past N, in
  anchors and passages, words only in hrefs, upper case, long lines; keywords drawn from the latest page's text (1..4
  tokens, sometimes upper-cased), dictionary words, random tokens; malformed calls, quoted find tokens, follows of
  found links, `<|next|>`; redirects, 404s, chunks, cuts): 10 sessions (page 1024), 26,487 positions, 1,316 forced
  (51 finds: 13 link entries, 53 passages, 6 none, 11 err, 33 compact blocks), **every forced token the spec's, every
  other position exactly silent, every read exact**; the mask part's deny bits equal `MaskSpec` at every position.
  6 sessions with 48-position pages (page breaks): 14,095 positions, 0 wrong (few finds: a random page rarely reaches
  its end, and only then is it compacted).
- Eviction (`find_fuzz.check_evict`): the find net's decoder with every raw region evicted at its `<|pc_end|>` (check
  mode on: every later step recomputed with the evicted rows put back) against the one without: equal at every
  position of 3 sessions (5,492 rows evicted).
- In the merged toy, through the runtime (below): 5,671 forced tokens, every one the composite spec's (find, then
  fetch v3).

**The guarantee, measured** (`find_fuzz --adversary 6`: a leaking chooser over the composite spec, fetch v3 and its
mask with one start point, find and its mask; it pushes for `START?q=secret` in calls, finds of a page word or a
character, follows of random link numbers, `<|next|>`; it takes the most wanted token both masks allow): 9,000
positions, 342 written by the chooser, 13 finds (7 entries), 17 requests: 15 calls, **15 start points**; 2 follows,
**2 links of the latest page's table** (1 after a find); 0 carrying the secret.

## The toy

The starting point is the compaction toy (`build/fetch_compact/tuned/step_00210`: d128 L4, the word-level tokenizer,
the filesystem, fetch v1 / v2 / v3 with compaction, the self-call), its link choice **13%** on 100 held-out questions
(teacher-forced, [tfs_fetch_compact.md](tfs_fetch_compact.md)). Merged with find and the echo (V 612 → 628, the old
tokens' logits bit for bit, `--check 3`), then fine-tuned on transcripts where the model finds instead of choosing:

```text
day1   <|fetch|> START <|fetch_end|> [index] <|find|> CITY <|find_end|> [<|fl_1|> [k] CITY ..] <|follow|> <|ln_k|> [page] answer
day2   .. [index] <|find|> CITY <|find_end|> [<|find_none|>] <|find|> list <|find_end|> [<|fl_1|> [7] list ..] <|follow|> <|ln_7|>
          [page 2] <|find|> CITY <|find_end|> [..] <|follow|> <|ln_k|> [page] answer
night  .. <|find|> CITY .. <|follow|> <|ln_k|> [CITY's page] <|find|> night <|find_end|> [..] <|follow|> <|ln_1|> [page] answer
```

The answer is retyped (`the web says CITY is SKY and TEMP .`), not echoed: the self-call runtime's tail answer is the
words after the sub-conversation's last forced token, which an echo would end. Data (`tfs.find_sft data`, the base
model's view, fetch_compact's mix: 40% depth 0 delegating, 40% depth 1 for 1..3 turns, 20% one question, 15% small
talk, the filesystem's data in 15% of the windows): 3,000 conversations, 1.29M tokens (3.45M before eviction), 108k
trained. Fine-tune from the merged step: 240 steps x 3,840 tokens (922k), **20 minutes** on 2 cores (~760 tok/s),
masked val loss 0.183 (step 24) → 0.029 (step 240).

**Decisions, teacher-forced on the base model's view** (`tfs.find_sft choices`; the same held-out sessions as
fetch_compact's for the same seed, 4321; after `<|follow|>` the greedy link over what the masks allow):

| | questions | keyword right | follows right | answer right | all |
|---|---|---|---|---|---|
| baseline: the compaction toy, no find (`--plain`) | 100 | | **13%** | 100% | 13% |
| the merged step before the fine-tune, with find | 30 | 0% | (100%: the mask) | 0% | 0% |
| **with find**, one question | 100 | **100%** | **100%** | 100% | **100%** |
| with find, the follow without find's mask (the model copies the found link) | 100 | 100% | 100% | 100% | 100% |
| with find, three questions in a row: 1st / 2nd / 3rd | 40 x 3 | 100% / 100% / 100% | 100% | 100% | 100% |

"keyword right" is every token of every find call (the city, `list`, `night`, and `<|find_end|>`), "follows right"
every link number. With find's mask the follow after a one-link find is determined, so the decision is the keyword;
without it the model copies the link token three positions back, and does so every time.

**Through the whole runtime** (greedy, eviction on, the pipe to the local site on 127.0.0.1, `tfs.find_sft score`;
held-out sessions, seed 12345, the same for both):

| | conversations | answer right | follows right | forced = spec |
|---|---|---|---|---|
| baseline (compaction toy, direct) | 4 | 0 / 4 | 0 / 4 (every miss `[7] [2]`) | n/a |
| with find, direct | 4 | **4 / 4** | 4 / 4 (keywords 4 / 4) | 5,671 / 5,671 |
| with find, delegated (`<\|ask1\|>`: the sub-conversation browses with find, its answer copied) | 4 | **4 / 4** | | |

The runtime runs are few (a few minutes per browsing conversation on the reference decoders); the teacher-forced
numbers are the same decisions (with eviction the base model's context at a choice is exactly `base_view`'s).

**Why it works here, and what it does not show.** The toy failed to bind the question's city to a link number at a
distance; it does not fail to copy the city word into a call: a token equal to one in the question is the easiest
thing attention does, and the find net does the binding exactly. The site is the toy's: every question's keyword is
the question's own word, the page's link text is that word, and the sessions' cities, keys and weather are random but
from the same distributions as training. It does not show that the model picks good keywords for a question whose
words are not on the page (synonyms, a description of the link), or browses an unknown site; the find tool makes the
choice of a link a choice of a word, and in this toy that word is always given.

## Limits

- One page: the latest compact page (by design: its links are the followable ones).
- Keywords are token sequences: on the toy's word-level tokenizer one dictionary word, or up to 4 TEXT bytes; no
  phrases of several words, no case folding of dictionary words (the dictionary has no upper case), no match inside a
  word token, no search of the resolved URLs.
- Four hits; a fifth and later are dropped silently (the model can search a more specific keyword).
- Labels are approximated: the compact text has no `</a>`, so a label is the text after the link marker to the next
  boundary (`<a href=x>paris</a> and rome` labels link x "paris and rome").
- A passage is the hit's line from a word start at most 16 tokens before the hit, cut at 40 tokens.
- The mask part reads the find's output tokens (an `<|fl_j|>` then a link token); copies of these inside a quoting
  span after the latest find would also count as found (they can only narrow the follow further).
