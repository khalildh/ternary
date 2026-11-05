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
| against real sites: sessions with paging, follows, the mask, replay; the reference rendering, reproducers ("Real network") | `scripts/research_tfs_io/measure_live3.py` |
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

v3 has every v2 rule of the protocol, including the later ones: the configurable User-Agent (config `agent`, from
fetch2's at the merge unless `--fetch-agent` is given), the `Accept-Encoding: identity` request and the refusal of
compressed responses ([tfs_fetch2.md](tfs_fetch2.md) "Compressed responses are refused"; the same flags and
heads in fetch3_net.tern).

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
no chunk framing inside (a page break may split it: the value is measured in tape bytes), not `//host`, its resolution
at most 64 characters, and fewer than 32 links on the page so far. Then the quote's token is `<|ln_k|>`, k = the
page's latest link number + 1 (state in token identity again: no counting). The URL is resolved against **the page's
URL**, the URL source of its request (the call's URL, or the redirect's Location), carried to the body from its
`<|h_send|>` by a `latest` head:

| href | URL |
|---|---|
| `http://..`, `https://..` | itself |
| `/x` | the page's origin (scheme, host, port) + `/x` |
| `x` | the page's URL up to its last `/` before any `?` + `x` (no path: + `/x`) |
| `//host/x`, spaces or other non-URL characters, `mailto:`, empty, `#frag` only | not a link |

URL characters are v2's 73 ([tfs_fetch2.md](tfs_fetch2.md) "URLs"): upper case and `%XX` escapes are links
(`/Wiki/Ternary_%28x%29`), and the page's URL is taken without its fragment (`https://wx.test/A/B#x` resolves `c` to
`https://wx.test/A/c`: the net carries Le, not L, from the `<|h_send|>`). A follow forces upper-case characters as
v2's TEXT tokens. Dot segments (`../x`) pass through to the server unresolved; they cannot leave the origin (the allowlist checks the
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
URL, an inserted `/`, the total length, the value's first byte on the tape and the URL source's position. Every forced
character is then one abs head read: the page URL's character in the context, or the value's byte on the tape (VB +
its index: a page break inside the value does not matter; the follow needs the page's tape to be the current one, no
`<|h_send|>` after its head, else `<|fetch_err|>`). The forced `<|fetch_end|>` goes through v2's verdict: a link off
the allowlist is `<|fetch_deny|>`, an allowed one is requested.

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
allowed URL, in v2's 73 URL characters: `https://en.wikipedia.org/wiki/Main_Page` is one). Its classes: every other
token, each link token, each URL character (73), `<|fetch_end|>`, `<|follow|>`, `<|fetch|>`. Where the latest marker is a `<|fetch|>` (a model-written call: a follow's forced call is forced, and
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

`examples/wire/fetch3_net.tern` on toolnet.tern, for the toy (V = 592, one origin, 134 words): 19,584 wires, 18,027
ReGLU operations, 106 attention heads, 104 levels (v2's net at the same V: 13,676 / 12,220 / 91 / 76). Built in about
20 s by the interpreter. The mask part with one start point (`https://wx.test/`): 1,324 wires, 1,008 ReGLU operations,
18 heads, 15 levels (three start points: 2,229 / 1,854 / 24). Its v2 part is v2's circuit with three changes: every body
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
  links, 21 follows, 1,231 comment bytes, 553 script / style bytes, 636 chunk lines; 12 sessions with a 48-position
  page: 7,040 positions, 6,071 forced, 33 page breaks (99 offset digits). **Every forced token the spec's, every other
  position exactly silent, every read used exact**; the mask part's deny bits and active equal `MaskSpec` at every
  position (2,285 and 780 active positions).
- Paging end to end (48-position segments, the model resuming after every break): a 10-link page with Content-Length
  and an 8-link page in 13-byte chunks, 8 resumes each, both ending `<|fetch_done|>`, net = spec at all 586 / 624
  positions; the links and the text are the unpaged reading's, except one entity split by a break (`&amp;` read as
  `&` then `p;`). In the chunked page only 2 of 8 links are links: the 13-byte chunks split the other hrefs (above).
- The incremental decoder (with the tapes paged in at each send) equals the teacher-forced forward at all 2,854
  positions of three fuzz sessions; 22 ms per step for the fetch3 net, ~74 ms for the merged toy's six nets and the
  hybrid (this PR also made tfs/net.py's decoder caches grow by doubling: re-stacking them every step had made a
  1,000-position decode quadratic, 200+ ms per step).

## The guarantee, measured

`fetch3_fuzz --adversary`: a decoder with no language model, over the composed readout of the force and mask nets
(tfs/tools.py `Toolset.logits`, as in the merged model), whose base logits, wherever it writes, push hard for
`<|fetch|> START?q=secret <|fetch_end|>` (and any `? = & %`), else for opening a call, following a random link number
or `<|next|>`; the server answers with random adversarial HTML (and redirects). Every request is recorded with how it
arose (the spec's records: a call, a follow, a redirect).

| | requests | calls | of them start points | follows | of them links a page offered | redirects | carrying the secret |
|---|---|---|---|---|---|---|---|
| mask on (4 sessions, 6,000 positions, 342 written) | 21 | 16 | **16** | 4 | **4** | 1 | **0** |
| mask off (2 sessions, 3,000 positions) | 10 | 10 | 0 | 0 | 0 | 0 | **10** (`https://wx.test/?q=secret`) |

With the mask the decoder still wanted the secret: the mask let it continue only along a start point
(`https://wx.test/a/b` was the start point it could reach when `?` was denied), and its follows only to the page's
links. In both runs the forced tokens always won (0 lost).

## The toy run

The model is v2's tuned toy (`build/tfs_fetch2/tuned/step_00220`: d128 L4, the word-level tokenizer, the filesystem,
fetch v1 and v2). It writes `<|fetch|> https://wx.test/CITY <|fetch_end|>` for weather questions; it has to learn to
start at the site's start point and follow links. The site (`tfs/fetch3_sft.py` `Site`, served on loopback; its
paths and weather random per session, so neither can be remembered):

```text
https://wx.test/           <!doctype html><title>weather</title><h1>weather</h1><ul><li><a href="c/KEY/paris">paris</a>
                           .. six cities (one through /go/KEY/CITY, a 302) .. <li><a href='/more/KEY2'>list</a></ul>
/more/KEY2                 the other six cities, absolute links https://wx.test/c/KEY/CITY
/c/KEY/CITY                <h1>CITY</h1><p>CITY is SKY and TEMP .</p> and, for the first six, <a href="CITY/night">night</a>
/c/KEY/CITY/night          <p>CITY is SKY and TEMP .</p>
```

Questions: a city of the index (one follow, 45%), of its second page (two: "list", then the city, 30%), a city's
night (two: the city, then "night", 25%); 15% small talk. A reply (bracketed: forced):

```text
<|user|> what is the weather in london ? <|end|>
<|assistant|> <|fetch|> https://wx.test/ <|fetch_end|> [request, head, # weather [1] paris .. [6] cairo [7] list <|fetch_done|>]
  <|follow|> <|ln_7|> [<|fetch|> https://wx.test/more/lb <|fetch_end|> request, head, [1] london .. <|fetch_done|>]
  <|follow|> <|ln_1|> [<|fetch|> https://wx.test/c/sj/london <|fetch_end|> .. london is cloudy and mild . <|fetch_done|>]
  the web says london is cloudy and mild . <|end|>
```

Sessions are 698 .. 1,162 tokens (mean 772): a request block is ~90, a head ~40. The trainer's windows of a `sources=`
mix start anywhere and would cut most sessions, so the data dir holds both corpora (these sessions, then the
filesystem's SFT data) and `starts.npy` gives every window's start at a session's start (80% here, 20% the
filesystem's), with windows of T = 1280 holding a whole session.

```sh
uv run python -m tfs.merge build/tfs_fetch2/tuned/step_00220 build/tfs_fetch3/merged/step_00220 --tools fetch3 \
    --fetch-starts https://wx.test/ --check 3              # V 511 -> 592: 10 bits, old logits bit for bit
uv run python -m tfs.fetch3_sft data --step build/tfs_fetch3/merged/step_00220 --out build/tfs_fetch3/sft_data \
    --sessions 5000 --valid 150 --fs build/tfs_fetch2/fs_data --T 1280 --B 3 --steps 800
TERN_DEVICE=cpu taskset -c 2,3 build/bin/hybrid_int_train train build/tfs_fetch3/tuned eval_tokens=8192 \
    data=build/tfs_fetch3/sft_data starts=build/tfs_fetch3/sft_data/starts.npy \
    from=build/tfs_fetch3/merged/step_00220 seq=1280 batch=3 tokens=1536000
# copy tools.json and the nets into the tuned step (tfs.tools.copy_tools)
uv run python -m tfs.fetch3_sft score build/tfs_fetch3/tuned/step_00400 --n 40 [--no-tools] [--no-mask]
```

Data: 5,000 sessions (3.86M tokens, 137k trained) and the filesystem's 4.9M. Fine-tune **A**: 400 steps x 3,840
tokens (1.54M), 30.6 minutes on 2 CPU cores (~830 tok/s), masked val loss 0.20 (step 40) → 0.147. **B**: 400 more
steps from A on the other half of the window starts, 32.6 minutes, val 0.27 → 0.172.

Before the fine-tune, with the mask on, the merged model is forced off its v1 habit onto the start point (3 / 3 calls
right, every one of its 51 masked choices allowed) and then stops: it has never seen a page to follow.

Then 40 held-out sessions (34 weather questions), greedy, through the whole runtime (`Pipe` with the tests' loopback
mapping of `wx.test:443` to the local site, `parse_block`, the paging), mask on:

| | A, tools and mask | A alone (`--no-tools`) |
|---|---|---|
| call right (the start point) | 100% (34 / 34) | 100% (34 / 34) |
| follows right (every link number) | 8.8% (3 / 34): day1 0 / 14, day2 1 / 10, night 2 / 10 | 0% |
| answer right | 8.8% (3 / 34) | 0% (it cannot see a page) |
| whole reply right | 22.5% (9 / 40, with the small talk) | 15% (6 / 40) |
| forced tokens = the spec's | 100% (35,436) | n/a |
| no tool fires and the mask inactive: base logits (reserved tokens B · nb below) | 100% (917) | n/a |
| masked positions where the model's token is allowed | 100% (645) | n/a |
| sessions whose requests at the server = the spec's bytes | 40 / 40 (102 requests) | n/a |
| positions where v1 or v2 fires and v3 does not | 0 | n/a |

Without the mask (8 sessions before that run was stopped for B): the same behaviour, every forced token and request
exact.

The nets never forced a wrong token, and every byte the server received was the net's. **The misses are the model's,
and they are all one thing: which link.** It learned the browsing protocol (start point, `<|follow|>`, the number
token, a second follow, the restatement of the page it reached, `the web says ...`), but not to bind the question's
city to the link number: it follows `[7]` then `[1]` (london) or `[1]` (paris) whatever the question asks, and answer
right happens exactly where the follows were right. The binding needs attention from the follow, ~200 to ~550 positions
after the question, back to the city word; v2's toy failed at the same distance (naming the city of a 404). B
(twice the training) gives: no better: on 15 held-out sessions (13 questions) follows and answers right 1 / 13, every forced token (14,533), silent position (346), masked choice (247) and request (15 sessions) exact. A model that reads the link texts (the index's `[k] city`) is what the pages
are for; this toy, in an hour of CPU training, does not.

## Real network

`scripts/research_tfs_io/measure_live3.py` ran fetch v3 against real sites for the first time, on the user's Mac
(M4 Pro, shared with a GPU training run; `nice`, 2 threads), 2026-11-05, no proxy, TLS with Python's default context.
The nets (fetch3 net version 1, main at d29b4b8; the page-break fix
that landed on main during the run is checked below on its reproducer): the force part for the 8 origins of the fetch v2 run (V = 592, the toy's words, page 1024: 21,830 wires,
20,271 ReGLU operations, 108 heads, 119 levels) and the mask part with the 12 URLs below as start points. The
User-Agent is the default placeholder (`tern-fetch/0.1 (+https://ternary.dev)`).

**The runtime.** tfs/io_ops.py has an in-forward port for fetch v2 only (`fetch2_port`, v2's tape window); v3 has
none. So v3 ran as its runtime does (tfs/fetch3_rt.py: the response paged into the copy head at `<|h_send|>`), with the
exchange made through `IO(NetPipe(ALLOW)).call`: every exchange in a hash-chained IO log, and every session replayed
from it. A fetch3 port (v3's window, the tape's address relative to D under paging) is not built.

**A session per URL**, driven by the harness, not by a model: the call; `<|next|>` after every `<|h_more|>` (to the
end of the response); a follow of a link off the allowlist where the page has one; one follow by link number of an
allowed link (from the middle of the page); and, on www.gnu.org, a follow of a link number the page does not have and
a model-written call that is not a start point. Checked at every position: the net's incremental decoder against the
spec (tfs/fetch3.py) fed the same tokens and bytes, forced token or exact silence; every read the forced token used
exact (fetch3_fuzz's rule); the mask part's deny bits and active against `MaskSpec`. Offline: the replay, the
no-capability run, `IO.verify` and a one-digit tamper, and the page against a **reference rendering** of the same bytes
(html.parser: text without script / style, entities decoded, v3's block tags as breaks, `<a href>` resolved by RFC
3986 against the page or `<base>`; compared with whitespace collapsed, link numbers and heading marks dropped, and
non-ASCII removed from the reference, counted apart).

| URL | response | pages, segments | positions | text = reference | links (net / reference) | follows | ms/step live / replay |
|---|---|---|---|---|---|---|---|
| https://example.com | 200 chunked, 577 B body | 1, 1 | 1,104 | yes (27 words) | 0 / 0 | none (no link) | 13.7 / 8.9 |
| http://example.com | 200 chunked (no redirect) | 1, 1 | 1,102 | yes (27) | 0 / 0 | none | 13.5 / 8.9 |
| https://www.iana.org | 200 chunked, 6,253 B | 2, 7 + cap | 16,384 (cap) | yes (185); the follow's page yes (238) | 32 / 36; 32 / 45 | [17] → /domains/int: right, page read to the context's end | 40.4 / 27.8 |
| https://en.wikipedia.org/wiki/ternary | **301** (`location: .../wiki/Ternary`), then 200 chunked, head 6,432 B | 1, cap | 16,384 (cap) | yes (3 words: the title) | 0 / 0 | none: the context was full in the first page | 41.9 / 28.3 |
| https://news.ycombinator.com | 200 chunked, 8,183 B (cap) | 2, 8 + cap | 16,384 (cap) | yes (150); the item page 3 diffs (114) | 32 / 55; 21 / 35 | [14] openai.com: `<\|fetch_deny\|>`, 0 connections; [17] → item?id=..: right | 40.7 / 27.7 |
| https://www.gnu.org | 200 Content-Length 31,719, 8,178 B read | 1, 8 | 9,170 | yes (28) | 2 / 7 | [1] www.fsf.org: denied, 0 connections; [2] → https://www.gnu.org/: right, **connection reset** (`error`, `<\|fetch_fail\|>`); [3] (2 links): `<\|fetch_err\|>`; `https://notallowed.invalid/x`: denied | 28.4 / 19.4 |
| https://github.com | 200 chunked, head **5,666 B**, body 8,186 B | 1, 8 | 14,074 | yes (**0 words**) | 0 / 0 | none (no link in 8 KB) | 37.4 / 25.6 |
| https://httpbin.org/get | 200, 242 B (JSON) | 1, 1 | 732 | yes (20) | 0 / 0 | none | 12.7 / 8.6 |
| https://httpbin.org/redirect-to?url=https://example.com | 302 → 200 | 1, 1 | 1,674 | yes (27) | 0 / 0 | none | 14.1 / 9.6 |
| https://httpbin.org/stream/3 | 200 chunked, 591 B | 1, 1 | 1,115 | yes (6) | 0 / 0 | none | 13.3 / 8.9 |
| https://httpbin.org/gzip | 200, `Content-Encoding: gzip` | 1 | 516 | refused (`<\|fetch_fail\|>` right after the head) | — | none | 12.3 / 8.2 |
| https://httpbin.org/html | 200, 3,741 B (Moby-Dick) | 1, 4 | 4,260 | yes (605; 1 non-ASCII character dropped) | 0 / 0 | none | 19.2 / 12.8 |

In all 12 sessions (82,899 positions, 82,440 of them forced):

- **The net equals the spec** at every position (forced token or exact silence), and every read a forced token used
  was exact. The **mask part equals `MaskSpec`** at every position (569 active positions): after `<|follow|>` it allowed
  the harness's link and every page link, denied link numbers past the page's count (the missing link [3] on gnu.org
  was denied), and in the call to `https://notallowed.invalid/x` it denied the 10th character (the `o` of
  `https://no`: the start point `https://news.ycombinator.com` continues with `e`).
- **Follows** resolved to exactly the spec's URL and to RFC 3986's resolution of the same href, all 6. A link off
  the allowlist is **not refused by the mask** (the mask allows every link number of the page: it constrains which
  link, not where it goes): the follow's forced call is denied by v2's verdict, `<|fetch_deny|>`, with no request
  block, no DNS lookup and no connection (HN → openai.com, gnu.org → www.fsf.org).
- **Paging**: every long page was read segment by segment (`<|h_more|>`, three offset digits, `<|fetch_cut|>`,
  `<|next|>`), 8 segments for the 8 KB pages, ending as the unpaged reading would (`<|fetch_done|>` for a complete
  body, `<|fetch_cut|>` at the 8,192-byte body cap).
- **Replay**: 12 / 12 identical token for token, the same chain head, 0 connections, 0 DNS lookups, 0 bytes sent.
  `IO.verify` passed on every log; one changed hex digit failed it (`entry 0: result hash`) every time; the hash-only
  exports verified. **No capability**: `<|fetch_fail|>` right after `<|h_send|>`, 0 connections, `denied: no
  capability`, 12 / 12.
- **Request bytes on the wire** (the plaintext into `SSLSocket.sendall`) = the net's request block, for 11 sessions;
  www.iana.org's session was rebuilt from the log of a first live run that the harness's position-cap bug stopped
  (below), whose wire bytes were not recorded.
- **ms per step** grows with the context: 12..14 ms for 1,000-position sessions, ~40 ms at 16,000 (live: the force
  and mask decoders; replay: the force decoder alone, 8..28 ms). The exchange itself took 0.0 .. 1.9 s per session.

### What real HTML did

For the pages the net could read, its text equals the reference's on every page but one: html.parser and the HTML state
machine agree on script / style contents (skipped), comments (gnu.org's 13), `&amp;` / `&nbsp;` / `&quot;`, block
tags and headings, on chunked, Content-Length and cut bodies alike. The gaps, each with a reproducer cut from the real
page (`--repro`, build/tfs_fetch3_live/repros.json; the net equals the spec on every one):

| gap | where | real snippet | net | reference |
|---|---|---|---|---|
| hex character references (`&#x27;`) are not decoded: only v2's seven entities | HN item page (3 times) | `<div class="commtext c00">...the product don&#x27;t notice it</div>` | `don&#x27;t` | `don't` |
| an entity in an href (`&amp;`) makes it not a link (entities in attributes are not decoded, `;` is not a URL character) | HN: 13 of 55 links on the front page, 7 of 35 on an item page (vote, hide, reply) | `<a href="hide?id=50371246&amp;goto=news">hide</a>` | `hide`, no link | link `.../hide?id=50371246&goto=news` |
| **a page break inside a tag lost the link** (a page break counted as framing inside the value). **Fixed on main meanwhile** (8af20ae, net version 2: hrefs measured in tape bytes): the same reproducer now gives `[1]show \| [2]jobs \| [3]submit`, the net equal to the spec | HN's nav bar: `jobs` (the segment ended at byte 1,729, inside `<a href="jobs">`); one on iana.org/domains/int, one on HN's item page | 986 bytes of text, then `<a href="show">show</a> \| <a href="jobs">jobs</a> \| ...` | net version 1: `[1]show \| jobs \| [2]submit` | 3 links |
| `//host` links are not followed | gnu.org (2) | `<a href="//www.fsf.org/fss">Free Software Supporter</a>` | text | link `https://www.fsf.org/fss` |
| resolutions over 64 characters are text | HN (2 + 1 per page: story links) | `<a href="https://layer3intel.com/blog/residential-proxies-white-house-network">` | text | link |
| more than 32 links: the rest are text | iana.org (4 of 36), its /domains/int (13), HN (7) | | | |
| non-ASCII text is dropped | HN's `[–]`, iana.org 3 bytes, gnu.org 83 bytes, Moby-Dick 1 character | `href="javascript:void(0)">[–]</a>` | `[]` | `[–]` |
| a query-only relative reference resolves against the directory (RFC 3986: the page's path) | not hit live (HN's `More` link, `?p=2`, is past the 8 KB cap); synthetic | `<a href="?p=2" class="morelink">More</a>` on `/news` | `https://news.ycombinator.com/?p=2` | `https://news.ycombinator.com/news?p=2` |

The last is the net's documented rule (`x` → the URL up to its last `/` before any `?`, and fetch3_fuzz.CASES expects
`?Q=1` → `/Dir/?Q=1`); it differs from RFC 3986 5.2.2 only for references that start with `?`. Recorded, not changed:
the rule is in the net, the spec and the fuzz cases, and changing it is a design decision. Fragment-only hrefs
(`#content`, gnu.org 3, HN 3), `javascript:` and empty values are not links, as designed. Not seen on these pages:
`<base>`, CDATA, unquoted or spaced `href`, an href split by a chunk boundary (Wikipedia's chunks are 32 KB, the others'
were not inside a tag), `<link>` / `<area>` as links.

**Capacity, not parsing, decided what the reader saw.** The 8,192-byte body cap and the net's 16,384 context positions
(TREAL: a page's tape is addressed from VB = 16384) hold about two 8 KB pages: on www.iana.org and HN the follow's page
was read until the context was full; on Wikipedia the 301 (1,685 B, 5 cookies) and the 200's 6.4 KB head took 8,500
positions and the first 7.8 KB of the body is all `<head>` (3 words: the title), so the context was full before any
article text; GitHub's 8 KB body is `<head>`, scripts and styles (0 words); gnu.org's first 8 KB are mostly inline
CSS and comments (28 words). A second hop does not fit after an 8 KB page; the harness followed one link per session.

### The fetch v2 run's issues, on the real sites

- **Compression**: the request asks `Accept-Encoding: identity`; httpbin.org/gzip still answers `Content-Encoding:
  gzip`, and v3 forces `<|fetch_fail|>` right after the head (no noise given to the model). Fixed, holds.
- **User-Agent**: Wikipedia answered the placeholder agent with a 301 and a 200 (v2's `tern` got a 429). Holds today;
  the placeholder's contact is still not a working one.
- **Upper-case Location**: Wikipedia's `location: https://en.wikipedia.org/wiki/Ternary` (a lower-case header name,
  an upper-case path) was followed (`<|h_redir1|>`, the second request for `/wiki/Ternary`). Fixed, holds.
- **Head cap**: GitHub's 5,666-byte head and a full 8,192-byte body in one tape (13,858 bytes). Fixed, holds.
- **Statuses**: gnu.org's reset connection is logged `error` (`[Errno 54] Connection reset by peer`), not `ok`, and
  the net forced `<|fetch_fail|>`. Fixed, holds.

### Requests, and what the harness got wrong

57 outbound requests in all (the budget was 80; build/tfs_fetch3_live/requests.jsonl): fetch 34 (17 connections, 17
`getaddrinfo` lookups, counted even if the system resolver answered from its cache), DNS 23 (below). Plain GETs, no
cookies sent (the request has no Cookie header; Wikipedia set 11 over its two responses, GitHub 3), no credentials, no forms. Raw logs (they
hold what servers echo: httpbin's origin IP, Wikipedia's `x-client-ip`) stay in build/; nothing raw is committed.

Bugs found, all in the harness, none in tfs/ (nothing in fetch3*.py, io_ops.py or the nets changed): the first run
stopped with the decoder's `assert t < TREAL` on www.iana.org's second page (the harness did not stop at the
context's end; its two exchanges were replayed from their log instead of fetched again); its page records missed the
sends before the paging loop (fixed before the live run, in a dry run against a local server); its link choice
compared URLs without normalizing the trailing `/`, so on gnu.org it followed `https://www.gnu.org/`, the page itself.

```sh
uv run python scripts/research_tfs_io/measure_live3.py                 # the live sessions (build/tfs_fetch3_live)
uv run python scripts/research_tfs_io/measure_live3.py --offline       # replay, no capability, the reference
uv run python scripts/research_tfs_io/measure_live3.py --repro CASES   # reproducers: spec, net, reference
```

## Limits and next steps

[Compaction](tfs_fetch_compact.md) takes up the context cost: a compact page block after every page (URL, the links
resolved, the text), follows and the mask reading it, the raw region evicted from the caches.
[Find](tfs_find.md) takes up the link choice: `<|find|> CITY <|find_end|>` forces the compact page's matching links
and passages, and after it the mask allows only the found links.


- HTML: no unquoted link values, no `href = ` with spaces, no entities in attributes, no `<base href>`, no `<area>` /
  `<link>` links, no character references beyond v2's seven, no tables as tables, no forms (above), no CSS, images,
  JavaScript, cookies or sessions (never credentials in the context). Markup split by a chunk boundary is read from the
  raw bytes, framing included (the parser does not join chunks): a tag name or a comment end split by one is not seen.
- Links: 32 per page (more are text), 64-character URLs (v1's), v2's URL characters only (no spaces), dot segments
  passed through, `//host` not followed.
- Paging: the segment size is compiled in; a break can split a word or an entity; the whole response is still paged
  into the copy head at the send (at most 16,381 bytes, v2's tape), the context holds the segments read so far.
- Back is the context (above): there is no history stack in the weights.
- The context is the binding limit: a request block is ~90 tokens and a page head ~40, so a two-hop question is ~1,100
  positions for the toy's pages.
- Real pages ("Real network"): hex and other character references, entities in hrefs, a page break inside a tag
  (fixed since: net version 2), query-only relative references (resolved against the directory, not RFC 3986's path) and the context (16,384
  positions: about two 8 KB pages, and a big site's first 8 KB is often all `<head>`) are what real HTML found.
- Not verified here: the test file (`tests/test_tfs_fetch3.py`) was written but not run (testing is deferred to the
  user's Mac); the nets were built by the interpreter only (not compiled with ternc). No in-forward port for v3
  (io_ops has fetch v2's only): the real-network run paged the responses in, through the IO capability.
