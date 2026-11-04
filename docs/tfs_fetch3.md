# Fetch v3: a text-mode browser in the weights

[Fetch v2](tfs_fetch2.md) put HTTP into the compiled net: the request bytes, the head, redirects, the framing, and a
first reading of the body (tags dropped, entities, words). v3 makes the net a small **text-mode browser**: it reads the
body as HTML, numbers the links, follows them on the model's request, pages long documents, and, in its masking mode,
**restricts navigation** so that the model can no longer put data into a URL. The runtime is still v2's pipe.

| | v2 | v3 |
|---|---|---|
| the body | tags dropped by "the latest `<` / `>`", entities, words | an **HTML state machine** whose state is the token each byte becomes: tags, quoted attribute values (a `>` inside quotes stays inside), comments, `<script>` / `<style>` skipped, entities, block tags as line breaks, headings |
| links | none | `<a href="...">` whose value resolves to a URL becomes `<\|ln_k\|>` ("[k]"), k = 1, 2, .. per page |
| navigation | the model writes every URL | `<\|follow\|> <\|ln_k\|>`: the net looks link k up, resolves it (absolute, `/root`, `relative`), forces the call |
| long pages | the whole response in the context | segments of PAGE positions; `<\|next\|>` for the next one |
| exfiltration | any allowlisted URL, query string included | **masking mode**: only start points in a call, only the page's link numbers in a follow |

| part | file |
|---|---|
| the net: v2's protocol, the HTML machine, links, follow, paging; the mask part; silence theorems | `examples/wire/fetch3_net.tern` |
| the spec (the meaning the net is checked against), the layout, the embedding, the tool entries, `resolve`, `MaskSpec` | `tfs/fetch3.py` |
| the runtime: v2's pipe on fetch3's `<\|h_send\|>`, `enable` (allowlist, start points), the chat hand-over | `tfs/fetch3_rt.py`, `tfs/fetch_rt.py` `for_chat` |
| the fuzz (net vs spec: random and adversarial HTML, sessions with follows and resumes; the mask vs `MaskSpec`; the leaking decoder) | `tfs/fetch3_fuzz.py` |
| the toy site, SFT data, the evaluation through the runtime | `tfs/fetch3_sft.py` |
| the merge (`--tools fetch3 --fetch-starts ...`), the widened filesystem net | `tfs/merge.py`, `tfs/tools.py`, `examples/wire/fs_net.tern`, `tfs/net.py`, `tfs/ref.py` |
| tests | `tests/test_tfs_fetch3.py` |

```sh
uv run python -m tfs.merge RUN/step_N RUN3/step_N --tools fetch3 --fetch-starts https://wx.test/ --check 3   # on a v2 step
uv run python -m tfs.merge RUN/step_N RUN3/step_N --tools fetch,fs,fetch2,fetch3 --fetch-allow https://wx.test
uv run python -m tfs.fetch3_fuzz NET_DIR --cases                          # the hand-made pages
uv run python -m tfs.fetch3_fuzz NET_DIR --sessions 30 --mask MASK_DIR    # net vs spec; the mask vs MaskSpec
uv run python -m tfs.fetch3_fuzz NET_DIR --mask MASK_DIR --adversary 10   # the navigation guarantee, measured
uv run python -m tfs.fetch3_sft score RUN3/step_N --n 60 [--no-tools] [--no-mask]
```

## v3 is a mode of fetch v2

`fetch3` is a tool kind that extends `fetch` and `fetch2`: it uses v1's call, URL characters and final markers and
v2's TEXT bytes, request and response markers (`fetch_lo`, `fetch2_lo` in its config), and adds 81 tokens. Its net is
a **superset** of v2's: it answers every position v2 answers, with the same token, except in a body, where it reads
HTML. Its priority (4.5) is before v2's (5) and v1's (6), so in a merged model the arbiter gates both off wherever v3
fires, and v3 fires wherever they do (measured below: no position where v1 or v2 fires and v3 does not). Every v3
ending of a body is a marker v2 knows (`<|fetch_done|>`, `<|fetch_fail|>`, `<|fetch_cut|>`), so v2 is silent after
it; the page break forces `<|fetch_cut|>` for that reason.

## Tokens

| ids from LO | tokens | |
|---|---|---|
| 0 .. 12 | `<\|s_skip\|>` `<\|s_lt\|>` `<\|s_tag\|>` `<\|s_dq\|>` `<\|s_sq\|>` `<\|s_heq\|>` `<\|s_hdq\|>` `<\|s_hsq\|>` `<\|s_hdf\|>` `<\|s_hsf\|>` `<\|s_cmt\|>` `<\|s_scr\|>` `<\|s_sty\|>` | a body byte that is not text, by the parser's state |
| 13 | `<\|x_head\|>` | a heading starts (shown `\n# `) |
| 14 | `<\|h_more\|>` | the page segment is full |
| 15 .. 46 | `<\|pg_0\|>` .. `<\|pg_31\|>` | the byte offset where the segment stopped (three base-32 digits) |
| 47, 48 | `<\|follow\|>` `<\|next\|>` | the model writes these |
| 49 .. 80 | `<\|ln_1\|>` .. `<\|ln_32\|>` | links: forced in pages, written by the model after `<\|follow\|>` |

0 .. 46 are reserved (only forced). A body byte's token says what the byte is and **in which state the parser is**:

| state | its tokens | the next byte |
|---|---|---|
| DATA | TEXT bytes, words, `<\|s_skip\|>`, `<\|x_head\|>` | `<` + a letter, `/`, `!` or `?`: `<\|s_lt\|>` (or `<\|s_cmt\|>` for `<!--`); else v2's text rules |
| LT, TAG | `<\|s_lt\|>`, `<\|s_tag\|>`, `<\|ln_k\|>` | `>` closes (below); `"` / `'` open DQ / SQ; `=` after ` href` in an `<a>` tag (its first href) opens HEQ; else TAG |
| DQ, SQ | `<\|s_dq\|>`, `<\|s_sq\|>` | the same quote closes (TAG); everything else stays inside, `>` included |
| HEQ | `<\|s_heq\|>` (the `=`) | `"` / `'` open the link's value (HDQ / HSQ); `>` closes; else TAG (an unquoted href is not a link) |
| HDQ, HSQ, HDF, HSF | the value's bytes, then its fragment's (after `#`) | the closing quote: `<\|ln_k\|>` if the value is a link (below), else `<\|s_tag\|>` |
| CMT | `<\|s_cmt\|>` | `>` after `--` closes (DATA); `<!-->` and `<!--->` are closed comments, as in HTML |
| SCR, STY | `<\|s_scr\|>`, `<\|s_sty\|>` | `</script` / `</style` (either case) and a delimiter: `<\|s_lt\|>` |

A tag's `>`: after `<script` / `<style` the raw state; after `<h1>` .. `<h6>` `<|x_head|>`; after a block tag (open or
close: p br hr li ul ol dl dt dd tr div pre nav table title form main body header footer section article aside
h1-h6) a TEXT `\n` if the page has text and its latest text is not already a line break; else `<|s_skip|>`. Whitespace
collapses as in v2, a line break or heading counting as whitespace.

**Why the state is in the token.** The net is causal and has no recurrence through depth: a byte's state (am I inside
a quoted value?) depends on every byte before it, which hard attention cannot fold. But the state of byte i + 1 is a
function of the state of byte i and a few raw bytes around it (the tape's window, r[i − 28] .. r[i + 8]). Putting the
state into the token byte i becomes ([tfs_json.md](tfs_json.md)'s trick) turns the recurrence into one `latest` head:
the latest body token that carries a state (`last_cont`), whose `ST` feature is the state. Chunk framing between two
content bytes is skipped by that head (framing tokens carry no state). What needs memory beyond one byte is read by
`latest` heads keyed on state tokens: the latest `<|s_lt|>` carries its tag's kinds (closing, script, style, a,
heading, block: from the bytes after its `<`), the latest `<|s_heq|>` its value's kind (absolute, `/`, `//`), the
latest value byte the value's end, the latest bad value byte (not a URL character), the latest framing token.

### Links

At an href value's closing quote the net decides whether the value is a link: 1 .. 63 URL characters before any `#`,
no framing (chunk boundary, page break) inside, not `//host`, its resolution at most 64 characters, and fewer than 32
links on the page so far. Then the quote's token is `<|ln_k|>`, k = the page's latest link number + 1 (state in token
identity again: no counting). The URL is resolved against **the page's URL**, the URL source of its request (the
call's URL, or the redirect's Location), carried to the body from its `<|h_send|>` by a `latest` head:

| href | URL |
|---|---|
| `http://..`, `https://..` | itself |
| `/x` | the page's origin (scheme, host, port) + `/x` |
| `x` | the page's URL up to its last `/` before any `?` + `x` (no path: + `/x`) |
| `//host/x`, upper case, spaces, `mailto:`, empty, `#frag` only | not a link |

Dot segments (`../x`) pass through to the server unresolved; they cannot leave the origin (the allowlist checks the
origin, and the origin is the page's or the href's own). Entities in attribute values are not decoded (an `&amp;` in a
query is not a URL character: not a link).

### Follow

```text
<|follow|> <|ln_2|>                                              the model
<|fetch|> https://wx.test/c/q4/rome <|fetch_end|>                forced: link 2 of the current page, resolved
<|h_tls|> wx.test:443 <|h_req|> GET /c/q4/rome HTTP/1.1 ...      forced: v2's verdict and request (the allowlist)
```

The current page is the latest response (the latest `<|h_hend|>`). An index head finds the latest `<|ln_k|>` in a body
(query: the one-hot of the model's `<|ln_k|>`; keys: link tokens at body positions, so the model's own `<|ln_k|>`
never match); it must be after that `<|h_hend|>`, else `<|fetch_err|>` (no such link here, a stale link of an earlier
page, a non-link token after `<|follow|>`). The found link carries its resolution: the prefix length from the page's
URL, an inserted `/`, the total length, the value's position and the URL source's position. Every forced character is
then one abs head read at a computed position (the page URL's character, or the value's). The forced `<|fetch_end|>`
goes through v2's verdict: a link off the allowlist is `<|fetch_deny|>`, an allowed one is requested.

### Back, and paging

**Back** is the context: earlier pages stay where they were, and the model reads them again with its own attention. A
follow always refers to the latest page; to continue from an earlier page, fetch a start point again and follow (the
masked path), or (unmasked) write its URL.

**Paging.** A page segment holds at most PAGE positions (`--fetch-page`, 1024 by default; compiled into the net). At
the first content byte past it the net forces `<|h_more|>`, the byte offset as three base-32 digits `<|pg_a|>
<|pg_b|> <|pg_c|>`, and `<|fetch_cut|>`. The model may then write `<|next|>`: if the latest marker before it is that
`<|fetch_cut|>` (and the tape is the current one), the net reads the offset back and continues on the same tape:
everything in the body is computed in the tape's coordinates, vpos = pos − D + d with D the effective send position
(N − offset at the latest valid `<|next|>` N), so Content-Length, chunk sizes and the window all continue exactly.
Otherwise `<|next|>` is `<|fetch_err|>`. The runtime does nothing for it (the tape was paged in at the send). The
offset is written into the context because a running count cannot be read back by hard attention; three digits and a
`latest` head can. A word or an entity split by a page break is read in two parts (the break is in the tokens).

### The mask part

`fetch3_mask` (a companion part on fetch3's block: no tokens of its own, never fires; tfs/tools.py's masking mode,
[tfs_json.md](tfs_json.md)) is on when the merge or the runtime gives **start points** (`--fetch-starts`, each an
allowed URL). Its classes: every other token, each link token, each URL character, `<|fetch_end|>`, `<|follow|>`,
`<|fetch|>`. Where the latest marker is a `<|fetch|>` (a model-written call: a follow's forced call is forced, and
forcing turns masks off) every token is denied except the URL characters that continue a start point and
`<|fetch_end|>` where one is complete (a trie over the start points, from 64 back-heads on the call's characters).
Right after `<|follow|>` every token is denied except `<|ln_1|>` .. `<|ln_n|>`, n the current page's link count. And
`<|follow|>` itself is denied while the current page has no link.

## The navigation guarantee

**Statement.** Let a merged model decode with fetch3's mask on (start points S), choosing at every position a token
whose logit is not B · nb below the maximum (greedy, or sampling from the integer softmax: a denied token's logit is
B · nb = 2^24 · 10 lower in Q16, its probability exactly 0). Then every request the net sends is for a URL that is

1. a start point in S, written by the model in a call; or
2. the resolution of the href of link k on the latest page the runtime returned, 1 ≤ k ≤ n (its numbered links),
   chosen by the model's `<|ln_k|>`; or
3. the Location of a redirect in the response to 1, 2 or 3 (at most three in a row);

each also on the allowlist, and the request's bytes are a fixed function of that URL (v2). So **the bytes sent are a
function of S, the responses and the sequence of the model's choices** (which start point, which link number, when to
fetch at all): the model cannot construct a URL, and in particular cannot put data into a query string. Per request
it chooses among |S| start points or at most 32 links, so a server that serves the page sees at most
log2(max(|S|, 32)) = 5 bits per request through the choice, plus timing and the number of requests. That is the
channel left; v1 and v2 left the whole URL (≈ 6 bits per character, up to 64 characters).

**Why it holds.** (a) Forced tokens beat every mask: where a tool fires the masks are off and the forced token leads
by ≥ 2B minus the base range, so the follow's forced URL and every request byte are the net's. (b) The model's own
tokens inside a call are masked to the start points' trie, and after `<|follow|>` to the page's link numbers; a call
that does not spell a start point cannot be completed (every other token, `<|fetch_end|>` included, is denied until
one is complete). (c) The force net computes the follow's URL from the page's bytes and the page's URL only. (d) Other
copying tools (the filesystem reading a stored call, ask's copy, msg's copy) are ahead of fetch3 in priority: a copied
`<|fetch|> URL <|fetch_end|>` is quoted, not requested.

**What establishes it here.** The spec has the property by construction (tfs/fetch3.py: the follow's URL is
`resolve(page URL, href bytes)`, the mask's allowed set is the start points' trie). The nets equal the specs on every
position of the fuzz (below: the force net vs `Spec`, the mask net's deny bits vs `MaskSpec`). The leaking decoder
(`fetch3_fuzz --adversary`, below) measures it end to end. It is not a theorem in the weights: the silence theorems
are, and the rest is the differential fuzz.

**What it does not cover.** The truth of pages and prompt injection through them; the choice channel above; an
allowed origin whose pages link to user-controlled URLs (the link is the page's, but its target may be anyone's: keep
such origins off the allowlist, as in v1); runs without the mask (the default, as v1 and v2: then the model writes any
allowlisted URL).

## Forms (not built)

A GET form sends fields the user fills in as a query string: in a model's hands, fields it types are exactly the
channel the mask closes. Two designs would keep the guarantee: (i) forms whose every field takes a value from the page
itself (`<select>` options, radio buttons, hidden fields): each combination is a URL determined by the page, so the
net could number the options like links and force the query string from them; (ii) a field masked to a list of values
the page or the start configuration gives. Both need the net to collect a form's fields and options across the form
(more `latest` / index heads and state tokens, as for links), and (i) needs an encoding of the choice per field. Neither
is built; a form in a page is parsed as tags and text.

## Vocabulary: 10 bits

The toy after v2 is at V = 511: one free id below 512. The parser's states alone need 13 tokens and the links 32, so a
token-frugal design does not fit; v3 takes V to 592 and every tool's code from 9 to 10 bits. The merge exports every
net again at the new V (they read V from the merge); the filesystem's net took its width from its own layout (V0 +
139), so it gets an optional width (`fs_net.tern V0 OUT NB`, `ref.Layout(v0, nb)`, `net.export(d, v0, nb)`;
`FsTool` passes the merged width). On the toy: `--check 3`: the old tokens' logits equal bit for bit; the filesystem's
evaluation on the merged 10-bit step (`tfs.evaluate`, 30 held-out sessions) gives exactly v2's numbers: call 100%,
reply 99.1%, recall 50 / 50, forced 347 / 347, state 30 / 30.

## The net

`examples/wire/fetch3_net.tern` on toolnet.tern, for the toy (V = 592, one origin, 134 words): TBD wires, TBD ReGLU
operations, 106 attention heads, 104 levels (v2: 13,674 / 12,219 / 91 / 76). Built in about 20 s by the interpreter. The
mask part with one start point: TBD wires, TBD heads. Its v2 part is v2's circuit with three changes: every body
position is computed in the tape's coordinates (vpos, D: paging), the DATA rules replace "inside a tag" by the
state, and `<|s_skip|>` replaces `<|h_skip|>` for skipped content (so framing tokens and content tokens differ).

**Silence.** As in v1 and v2, every case bit is an AND over 0/1 bits with a phase bit among its positive inputs (v2's,
and: the token before is `<|follow|>`; the latest marker is a follow's forced `<|fetch|>`; `<|h_more|>`; the token is
`<|next|>`); the file proves `and_off`, `eq_bit`, `not_fired` when it loads.

### Checked against the spec

- Hand-made pages (`fetch3_fuzz.CASES`, 10): links (relative, root-relative, absolute with a query; their URLs),
  quoted `>` in attributes, comments (`<!---->`, `<!-->`, a link inside one), script and style (with `</a>` and `<`
  inside), entities, links that are not (unquoted, `href = `, `<link>`, `//host`, `#top`, empty, upper case, a space),
  fragments and a query on a page without a path, a relative link against a URL with `/` in its query, headings and
  block tags, text `<`: the reader's text and the link URLs as written, the net exactly the spec.
- Random sessions (`fetch3_fuzz.run`): start-point calls (and denied ones), follows of existing links, of absent and
  stale ones, malformed follows, `<|next|>` (valid and not), model text and stray link tokens; pages of random tags,
  attributes with quoted `>`, comments (closed and not), script / style (with their end tags misspelled), entities,
  headings, blocks, links of every kind (allowed, off the list, fragments, upper case, `//`, too long, `mailto:`,
  `./x`, more than 32 on a page), framed by Content-Length, chunks, to EOF, with redirects, 404s, v2's random
  responses and cuts. 30 sessions of 8 actions (page 1024): 35,001 positions, 32,675 forced, 99 request blocks, 103
  links, 21 follows, 1,231 comment bytes, 553 script / style bytes, 636 chunk lines; TBD sessions with a 48-position
  page: TBD. **Every forced token the spec's, every other position exactly silent, every read used exact**; the mask
  part's deny bits and active equal `MaskSpec` at every position (2,285 active positions in the 30-session run).

## The guarantee, measured

TBD

## The toy run

TBD

## Limits and next steps

- HTML: no unquoted link values, no `href = ` with spaces, no entities in attributes, no `<base href>`, no `<area>` /
  `<link>` links, no character references beyond v2's seven, no tables as tables, no forms (above), no CSS, images,
  JavaScript, cookies or sessions (never credentials in the context). Markup split by a chunk boundary is read from the
  raw bytes, framing included (the parser does not join chunks): a tag name or a comment end split by one is not seen.
- Links: 32 per page (more are text), 64-character URLs (v1's), URL characters only (lower case), dot segments
  passed through, `//host` not followed.
- Paging: the segment size is compiled in; a break can split a word or an entity; the whole response is still paged
  into the copy head at the send (at most 16,381 bytes, v2's tape), the context holds the segments read so far.
- Back is the context (above): there is no history stack in the weights.
- The context is the binding limit: a request block is ~90 tokens and a page head ~40, so a two-hop question is ~1,100
  positions for the toy's pages.
- Not verified here: the test file (`tests/test_tfs_fetch3.py`) was written but not run (testing is deferred to the
  user's Mac); the nets were built by the interpreter only (not compiled with ternc); no fetch left the machine
  (every exchange is with a local server through the tests' loopback mapping).
