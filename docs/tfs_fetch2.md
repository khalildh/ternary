# Fetch v2: the HTTP protocol in the net

[Fetch v1](tfs_fetch.md) put the allowlist in the weights and left everything else to a runtime: the HTTP request,
the response's status and headers, redirects, the body's framing, the text extraction, the tokenizing. v2 moves the
protocol into the compiled net and leaves the runtime a **pipe**: it opens the connection the net names, sends the bytes
the net wrote, and pages back the bytes it received. The net reads those bytes as it copies them and decides, byte by
byte, what the model sees.

| | v1 | v2 |
|---|---|---|
| the call | `<\|fetch\|> URL <\|fetch_end\|>` | the same (the model's v1 calls work unchanged) |
| the allowlist | in the net, at the call | in the net, at the call **and** at every redirect's Location |
| the request | the runtime's (the tern fetcher / urllib) | **the net's**: every byte forced as a token, built from the URL it checked |
| status, headers, Content-Length, chunked | the runtime | **the net** |
| redirects | the runtime (≤ 3, re-checked) | **the net** (≤ 3, counted in the tokens, re-checked in the weights) |
| tags, entities, whitespace | the runtime (`fetch_page.tern`) | **the net** |
| words → the model's tokens | the runtime (the tokenizer) | **the net** (a dictionary compiled in) for the words it knows; other text as byte tokens |
| connect, TLS, DNS, caps, log, cache | the runtime | the runtime (DNS: see "DNS" below) |

| part | file |
|---|---|
| the net: the verdict, the request, the response's parser, the text; silence theorems | `examples/wire/fetch2_net.tern` |
| the spec, the token layout, the net's embedding and tape, the tool's entry | `tfs/fetch2.py` |
| the runtime: connect / TLS / proxy, the allowlist and address checks again, caps, log, cache; the pager | `tfs/fetch2_rt.py` |
| the fuzz (net vs spec on random and hand-made responses; live, the decoder with the runtime against a server) | `tfs/fetch2_fuzz.py` |
| the toy run's SFT data and the evaluation through the runtime | `tfs/fetch2_sft.py` |
| the merge (`--tools fetch,fetch2`), the kind, the chat hand-over | `tfs/merge.py`, `tfs/tools.py`, `tfs/fetch_rt.py` `for_chat` |
| tests | `tests/test_tfs_fetch2.py` |

```sh
uv run python -m tfs.merge RUN/step_N RUN2/step_N --tools fetch2 --fetch-allow https://wx.test   # a step merged with fetch
uv run python -m tfs.merge RUN/step_N RUN2/step_N --tools fetch,fs,fetch2 --fetch-allow https://en.wikipedia.org
uv run python -m tfs.fetch2_fuzz NET_DIR --sessions 40          # net vs spec, random sessions
uv run python -m tfs.fetch2_fuzz NET_DIR --cases                # the hand-made responses
uv run python -m tfs.fetch2_fuzz NET_DIR --live --sessions 20   # decoder + runtime + a local server (net built for
                                                                # https://wx.test,http://127.0.0.1:8000,http://dead.test)
uv run python -m chat --model RUN2/step_N --backend ref --fetch-allow https://en.wikipedia.org   # off without it
```

## v2 is a mode of fetch

v2 is a tool kind of its own, `fetch2`, that **extends** the fetch tool: it needs v1's block (`fetch_lo`) and uses
v1's call tokens, its 46 URL-character tokens and its final markers (`<|fetch_done|>`, `<|fetch_fail|>`,
`<|fetch_cut|>`, `<|fetch_err|>`, `<|fetch_deny|>`), and adds 62 tokens. Its priority (5) is before v1's (6), and
its net answers every `<|fetch_end|>` (err, deny, or the request), so in a model with both, the arbiter always gates
v1's net off and v1 never fetches (v1 also never sees `<|fetch_data|>`, which v2 never forces). A model without
`fetch2` is v1 as before. Merging fetch2 onto v1's tuned toy (V 449 → 511) left every old token's logits bit for bit
(`--check 3`), and the model's v1 calls carried over: it writes the same call, and only reading the response is new.

## Tokens: how bytes are represented

**Bytes are tokens, one token per byte, and the token says what the byte is.** The 62 new tokens:

| ids from LO | tokens | |
|---|---|---|
| 0 .. 51 | `<\|b_XX\|>` | the 52 text bytes that are not v1 URL characters: upper case, space, `\t \n \r`, the other printable ASCII |
| 52, 53 | `<\|h_tcp\|>` `<\|h_tls\|>` | a request block follows (plain TCP / a TLS tunnel) |
| 54 | `<\|h_req\|>` | the request bytes follow the connect line |
| 55 | `<\|h_send\|>` | the runtime sends; the response's bytes follow |
| 56 | `<\|h_skip\|>` | a response byte that is not text |
| 57 | `<\|h_hend\|>` | the head's last byte (the LF of CRLF CRLF) |
| 58 | `<\|h_chunk\|>` | a chunk-size line's LF |
| 59 .. 61 | `<\|h_redir1\|>` .. `<\|h_redir3\|>` | a redirect followed: the count is the token |

With v1's 46 `<|url_c|>` tokens (a-z 0-9 . - _ ~ / : ? = & %, which are ASCII bytes too) they make **98 TEXT tokens**:
`\t \n \r` and every printable ASCII byte. Every v2 token is reserved (only forced), except, in steps merged since
URLs took upper case, the 27 below; the model writes URLs in v1's character tokens and those.

### URLs: upper case, escapes, fragments

The first real-internet run ([tfs_io_ops.md](tfs_io_ops.md) "Real network") found Wikipedia's redirect
`/wiki/ternary` → `/wiki/Ternary`: a Location with an upper-case letter, outside v1's 46 URL characters, so the net
failed instead of following. v2's URL characters are now 73 (`tfs/fetch2.py URLCH`, the nets' `UCH`): v1's 46, `A-Z`
(so `%XX` escapes in either case: `%2F`, `%2f`; `%` was one already, and its digits are not checked: the server
decodes), and `#`. They apply everywhere a URL is read: the model's call, the allowlist matcher, a redirect's
Location, v3's link hrefs, v3's follow and its start points.

- **Tokens.** Upper case and `#` are v2 TEXT tokens (`<|b_41|>` .. `<|b_5a|>`, `<|b_23|>`), the same ids as the
  response bytes; the net's `ISUC` feature (a URL character) covers them, and the request bytes they stand for are
  forced as those tokens. In a new merge the fetch2 block's config has `url_upper: true` and the 27 are not reserved,
  so the model can write them (in calls; elsewhere they are ordinary byte tokens it can learn to avoid). A step merged
  before has no `url_upper`: its model never saw these rows trained, so they stay reserved there (B nb lower) and it
  writes lower-case calls as before; its net still reads upper case in Locations and links.
- **Fragments.** Everything from the first `#` is the fragment: the call or Location may carry one, but it is never
  sent and never checked. The net computes Le, the length up to the first `#` (L without one: a "first `#`" AND over
  the slots before it), and uses Le wherever v2 used L for the request and the allowlist: the scheme checks, the
  origin match (`https://wx.test#x` is wx.test's root; `https://wx.test.evil#x` is denied), the host's end, the path.
  `https://wx.test/a#Top` sends `GET /a`. The length limits still count the whole URL (1..64 characters for a call,
  1..63 for a Location).
- **What stays as it was.** The scheme and the host are compared to the allowlist as written, so `HTTPS://...` is
  malformed and `https://WX.test/` is denied (origins are lower case); space, quotes, `<>`, `()` and other
  characters are not URL characters (write them as escapes). v1's net alone (no fetch2) keeps v1's 46.

Why this representation: the net is causal and positional, so a byte's parse state (in the head, in a tag, in a
chunk's data, ...) has to be readable from the context by hard attention, without recurrence through depth. Giving
every response byte its own position, **1-to-1 with the raw bytes**, makes the raw byte of position d + 1 + i a single
read at a fixed offset (no counting), and putting the state in the token (`<|h_skip|>` vs a TEXT token vs
`<|h_hend|>` / `<|h_chunk|>`) lets later positions find the events they need with `latest` heads (the latest
`<|h_hend|>`, the latest skipped `<` or `>`, the latest `<|h_chunk|>` with its size). A compacted text (only the kept
bytes) would need a prefix count, which hard attention cannot do exactly. The cost is context: the whole response,
markup and head included, occupies positions; and the token budget: 62 tokens fit the toy's free code space
(V 449 → 511, 9 code bits, the filesystem's net unchanged).

Bytes that are not text (non-ASCII, control bytes, the head, markup) become `<|h_skip|>`; the raw bytes themselves
are in the runtime's log (SHA-256) and in the cache, not in the context.

## The transcript

```text
<|fetch|> https://wx.test/oslo <|fetch_end|>                                   the model (v1's call)
<|h_tls|> wx.test:443 <|h_req|> GET /oslo HTTP/1.1\r\nHost: wx.test\r\n
          User-Agent: AGENT\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n <|h_send|>
                                                                               forced: the request
·································<|h_hend|>                                   forced: the head, one token a byte
···o s l [oslo] ␠ i [is] ␠ r a i n [rainy] ␠ a n [and] ␠ c o l [cold] ␠ .····    forced: the body
<|fetch_done|>                                                                 forced: the end
the web says oslo is rainy and cold . <|end|>                                  the model
```

(`·` is `<|h_skip|>`, `[w]` the base-vocabulary word token, spaces shown for reading.) The other endings:
`<|fetch_err|>` (malformed call) and `<|fetch_deny|>` (origin not allowed) at the call, before any I/O, as in v1;
`<|fetch_fail|>` and `<|fetch_cut|>` replacing a response byte; `<|h_redirN|>` at the head's end, then the next
request block.

## The request

At an allowed `<|fetch_end|>` (or a redirect's token) the net forces, from the URL's slots (the 64 character slots of
v1's net, read by abs heads):

```text
<|h_tcp|> | <|h_tls|>   AUTHORITY [":80" | ":443" when the URL has no port]   <|h_req|>
GET PATH HTTP/1.1\r\nHost: AUTHORITY\r\nUser-Agent: AGENT\r\nAccept-Encoding: identity\r\nConnection: close\r\n\r\n   <|h_send|>
```

PATH is the URL from the first `/` after the host (or `/`), AUTHORITY the host with its port as written. The net finds
the host's end (the first `/` from slot 8), whether there is a port (a `:` before it), the segment lengths, and for
each request position its segment and offset; slot bytes are read by one more abs head at a computed position. So
**the allowlist applies to exactly what is sent**: the connect target and the Host header are the checked URL's
authority, and the path is the rest of the checked URL, byte for byte. The request is one fixed shape: `GET`, HTTP/1.1,
those four headers: `User-Agent` (below), `Accept-Encoding: identity` (no compression, see below) and
`Connection: close` (the response ends with the connection; no keep-alive).

### User-Agent

The agent string is **baked into the net at export**, as the allowlist is: the request's constant bytes are compiled
in. It is configurable: `tfs.merge --fetch-agent "..."` (stored as the fetch2 / fetch3 config `agent`, so the chat
rebuilds the nets with it), `fetch2_rt.enable(..., agent=)` / `fetch3_rt.enable(..., agent=)`, the chat's
`--fetch-agent`, and for a bare net `Layout(..., agent=)` before `export` (the net program's AGENT argument). It must
be 1..120 printable ASCII characters (no CR / LF: it cannot add a header). The default is
`tern-fetch/0.1 (+https://ternary.dev)` (`tfs/fetch2.py AGENT`): **a placeholder**. The final string is not decided,
and `ternary.dev` is not owned by this project yet, so the URL in it is not a working contact. Some sites require
one: Wikipedia answered the old fixed `User-Agent: tern` with 429 (its User-Agent policy asks for a descriptive agent
with a contact URL or e-mail), so a deployment that fetches from Wikipedia should pass its own, e.g.
`--fetch-agent "my-bot/1.0 (+https://example.org/bot; ops@example.org)"`.

Nets exported before this (no `version.txt` in their directory, or another agent) are exported again when a tool
loads them (into a temporary directory; the step's files are left as they are), so a step merged before keeps
working with today's request, encodings rule and URL characters.

## The response, as the net parses it

The runtime pages the response's bytes r[0 .. n − 1] and a terminator r[n] (EOF: the server closed; CUT: a cap;
CFAIL: no connection or refused) into the copy head's virtual entries ("the tape"). Position d + 1 + i (d the latest
`<|h_send|>`) is byte i. Each tape entry carries the bytes of its window r[i − 28 .. i + 5] (the tape's embedding, as
the position table carries each position's neighbours' digits), so one read gives the net a byte and its neighbours.
The rules (tfs/fetch2.py `Spec`, which the net matches exactly):

**Head.** Every byte `<|h_skip|>` until CR LF CR LF, whose LF is `<|h_hend|>`; a terminator first: `<|fetch_fail|>`.
On the way, flags at the bytes that end them (keys for later heads):

- the status line, at byte 12: `HTTP/1.1 ` or `HTTP/1.0 `, three digits, then a space or CR;
- `\nContent-Length: D\r` (name in any case, one space, 1..7 digits), the latest one;
- `\nTransfer-Encoding: chunked\r` (any case);
- `\nLocation: ` (any case, one space), the latest one: its value is read later from the slots after it.

**At `<|h_hend|>`.** 200: the body. 301 / 302 / 303 / 307 / 308: the Location value must be 1..63 URL characters
(upper case, escapes and a fragment included: "URLs" above) ending at a CR, start with http(s)://, and **match the allowlist** (the same comparisons as the call's, on the
Location's slots); with fewer than three redirects so far (the latest of `<|fetch|>` / `<|h_redirN|>` gives the count)
the net forces `<|h_redir(N+1)|>` and the next request from the Location's slots; anything else (another status, no
or a bad Location, off the allowlist, relative, a fourth redirect): `<|fetch_fail|>`.

**Compressed responses are refused, not decoded.** The request asks `Accept-Encoding: identity`, but servers compress
anyway (httpbin.org/gzip sends gzip to a request without the header; [tfs_io_ops.md](tfs_io_ops.md) "Real network").
So at `<|h_hend|>`, whatever the status, a response with a `Content-Encoding` header whose value is not `identity` is
`<|fetch_fail|>`, before any body byte is read: no compressed bytes reach the model as text. The rule, exactly: every
`\ncontent-encoding:` in the head (the name in any case; `X-Content-Encoding` is another header) must be followed by
one space, `identity` (any case) and CR; anything else (`gzip`, `deflate`, `br`, `zstd`, `identity, gzip`, no space, an
empty value, a value the head ends in) refuses the response. In the net: a flag at the name's colon, a second flag ten
bytes later (or on the head's last byte) that reads the line back through the window (`\n` at r[i − 28]: it just
fits), two `latest` heads (`last_cename`, `last_cebad`), and at `<|h_hend|>` `ce_ref` = a refused line in this head, or
a name within nine bytes of the head's end; `ce_ref` gates both the 200 and the redirect case. The transcript shows
`<|h_hend|> <|fetch_fail|>` as for a 404; the reason is in the runtime's log: `Pager` adds `"refused":
"content-encoding: gzip"` to the exchange's record (`fetch2.refusal(body)`), and the spec has `encodings` /
`encoding_refused`. Decoding gzip in the net is not attempted (DEFLATE's Huffman tables and back-references are a
stateful decoder over the whole stream, far outside one-position-per-byte hard attention).

**Framing.** Transfer-Encoding: chunked wins over Content-Length; else Content-Length; else to EOF.

- Content-Length L: body bytes 0 .. L − 1, then `<|fetch_done|>` (extra bytes are not read); a terminator before:
  `<|fetch_fail|>` (EOF: the body is short) or `<|fetch_cut|>` (CUT).
- To EOF: `<|fetch_done|>` at EOF, `<|fetch_cut|>` at CUT.
- Chunked: a size line is 1..6 hex digits (either case) then CR LF, its LF `<|h_chunk|>` (the size parsed there, from
  the window); the data, then CR LF (`<|h_skip|>`); size 0, then CR LF: `<|fetch_done|>` on the LF. No chunk
  extensions, no trailers: anything else is `<|fetch_fail|>`. The net finds where it is from the latest `<|h_chunk|>`
  (its position k and size n): data while pos + 1 ≤ k + n, the CR LF after, the next size line from k + n + 3.

**Body text** (each data byte x, in order of precedence):

1. `<` opens a tag, a `>` closes it (the latest skipped `<` / `>` after the head says which): markup is `<|h_skip|>`;
2. an entity `&amp; &lt; &gt; &quot; &#39; &apos; &nbsp;` is its character's TEXT token on the `&` (read ahead in the
   window) and `<|h_skip|>` on the rest;
3. whitespace (space, tab, CR, LF) is a TEXT space if the latest text token after the head is not a space (leading
   whitespace dropped, runs collapsed), else `<|h_skip|>`;
4. a word character (a-z 0-9) that ends a word (the next byte is not one, or the framing ends there) whose run of
   word characters before it spells a word of the dictionary (1..12 characters) is **that word's base-vocabulary
   token**; other printable bytes are their TEXT token; non-ASCII and control bytes `<|h_skip|>`.

The dictionary is compiled into the net at the merge: every base-vocabulary token that is 1..12 characters of a-z 0-9
(134 words for the toy's word-level tokenizer; `fetch2_config` in tfs/merge.py). A word's earlier characters stay as
TEXT tokens and the word token stands on its last character, so the transcript keeps the spelling. With a BPE
tokenizer the same rule gives its whole-word tokens; text that is not a dictionary word is the model's to read in byte
tokens.

What the parser does not do: comments, `<script>` / `<style>` contents (kept as text), `>` inside a quoted attribute
(it closes the tag), numeric entities other than `&#39;`, upper-case words as words, non-ASCII text, gzip (refused,
above), HTTP/1.1 keep-alive, `100 Continue`, header folding, relative Locations.

## The net

`examples/wire/fetch2_net.tern`, on toolnet.tern: for the toy (V = 511, one origin, 134 words) 13,674 wires, 12,219
ReGLU operations, 91 attention heads and 76 levels (12,955 / 11,500 / 91 / 76 with three words; each dictionary word
costs an AND over its characters' `[token q − k is c]` bits, shared between words). Built in about 12 s by the
interpreter at the merge or when the chat starts with `--fetch-allow`.

- Level 1: `latest` heads on token features: the latest v2 / v1 marker (its kind is the phase), the latest
  `<|h_send|>` (d), `<|h_hend|>` (h), scheme marker (the request's start), `<|fetch_end|>`, redirect count, text token
  (is it a space); abs heads on pos − 1 .. pos − 11 (the word run, an entity's head).
- Level 2: the copy head on the tape at VB + pos − d (the window), and from it per-position flags: in the head; the
  status line; Content-Length's value; Transfer-Encoding; Location; a skipped `<` / `>`; a chunk's size; this
  position's byte and whether it is a URL character (a Location's bytes are `<|h_skip|>` tokens, so the slot heads read
  the byte from the window there).
- Level 3: `latest` heads on those flags, among them the URL source: the latest `<|fetch|>` or Location start,
  carrying its 64 right neighbours' position digits (v1's trick); then the 64 slot heads.
- The URL's checks (v1's, plus a Location's length by its first non-character slot and its CR), the allowlist match,
  the request's segments, the request slot head, the head / framing / chunk / text cases, the output code.

**Silence.** As in v1, every case bit is an AND over 0/1 bits with a phase bit among its inputs (the token is
`<|fetch_end|>` or `<|h_hend|>`, or the latest marker is one of the request / response markers); the file proves
`and_off`, `eq_bit`, `not_fired` when it loads. Outside a call or a response the output code and the fire bit are
exactly 0 and the base logits are untouched (reserved tokens B · nb lower).

**One tape at a time** in the decoder (the next `<|h_send|>` replaces it), and in the teacher-forced forward
`Fetch2Net.forward(toks, tapes=[(d, tape)])` every tape's entries are present, each masked to the positions whose
latest `<|h_send|>` is its own; the incremental decoder with the pager equals it (the live fuzz).

### Checked against the spec

- Hand-made responses (`fetch2_fuzz.CASES`, 30): Content-Length exact / short / with extra bytes / zero, to EOF,
  chunked (lower and upper hex, a bad size, a missing CRLF, a trailer), a redirect, a redirect to http, three
  redirects (followed), four (fail), a Location off the allowlist, relative, with two spaces, with upper case, none;
  404, `HTTP/2`, a head that never ends, LF-only line ends, a cut in the head and in the body, a refused connection,
  a denied and a malformed call, and a page of markup, entities, whitespace, words and non-ASCII bytes. The net
  forces the spec's token at every position and is exactly silent elsewhere, every read used exact.
- Random sessions (`fetch2_fuzz.run`): calls (allowed, denied, malformed), each answered by a random response:
  good (Content-Length right or wrong, chunked with random splits and hex case, to EOF), redirects (allowed, off the
  list, relative, too long, upper case, chains), bad statuses, broken heads, broken chunking, random bytes, truncated
  and cut tapes, refused connections; bodies of words, tags, entities (and broken ones), whitespace, punctuation,
  upper case, non-ASCII and control bytes. Three runs (30, 40 and 60 sessions of 3-4 calls): 87,428 positions,
  76,264 of them forced, 397 request blocks; in the 60-session run alone 18,370 `<|h_skip|>`, 19,347 TEXT bytes,
  196 words, 226 chunk lines, 159 heads ended, 20 redirects followed, 94 fails, 4 cuts, 85 dones, 36 errs and 21
  denials. **Every forced token the spec's, every other position exactly silent, every read used exact.**
- Live (`fetch2_fuzz.live`): the net's incremental decoder, the runtime's `parse_block` and `Pipe` and the paging,
  against a local socket server answering with random responses, random byte caps (64 .. 8192: CUT), and an
  allowlisted origin that refuses connections (CFAIL). 20 sessions: 8,577 positions, 7,250 forced, 47 sends (28
  answered, 19 refused, 4 cut at a cap): every decoder token the spec's, every read used exact, and in every
  session the bytes the server read were exactly the net's request blocks.
- Through the merged toy model and the chat's pager (below): every forced token the spec's, and the requests the
  server received byte-identical to the spec's.

## The runtime: a pipe

`tfs/fetch2_rt.py`. The `Pager` sits on the merged decoder (`dec.fetch`, as v1's): after a step at which the fetch2
net's `<|h_send|>` survived the arbiter, it reads the request block from the context (`parse_block`: the scheme
marker, the connect line's bytes, `<|h_req|>`, the request's bytes), calls `Pipe.send(scheme, target, request)` and
pages the tape (the bytes and the terminator) into the net's copy head. It parses nothing of HTTP. `Pipe`:

1. **The allowlist again**: the target's origin (`scheme://host:port`, or `scheme://host` for the default port) must
   be an allowed origin. The net only ever writes allowed targets; a pipe handed another refuses it (CFAIL).
2. **The cache** (`PageCache`, a TFS1 image as in v1), keyed by scheme, target and the request's SHA-256: a complete
   (EOF) response is stored as its bytes, and served again without I/O.
3. **The address**: every address the host resolves to must be public (v1's `public_address`: no loopback, private,
   link-local, multicast, reserved), and the connection goes to the checked address. Tests only: `allow_private=True`
   and `resolve={"wx.test:443": ("127.0.0.1", PORT)}` (a plain TCP stand-in for the web, which the constructor
   refuses without `allow_private`).
4. **The connection**: TCP; for `<|h_tls|>` a TLS tunnel (Python's `ssl` default context: certificates and host name
   checked), through the environment's HTTPS proxy with `CONNECT` when one is set (then the proxy resolves).
5. **Send exactly the net's bytes**, then receive until the server closes (EOF), a cap (then CUT) or `timeout`
   seconds (10, for connect, each send / receive and the whole exchange; then CUT). The head and the body have
   **separate caps**: `max_head` (8192 by default) bytes up to and including the head's CRLF CRLF, then `max_bytes`
   (8192) bytes of body after it, the whole tape at most 16,381 bytes (positions VB + i must stay below 32768, three
   base-32 digits). A head over its cap is cut, and the net fails there (no `<|h_hend|>`). Any failure before the
   first byte: CFAIL (the net forces `<|fetch_fail|>`). `fetch2_rt.caps(raw)` is the same rule on a whole response.
   **The context cost**: one position per response byte, head included (the head is `<|h_skip|>` tokens). With the
   defaults a response costs up to 8,192 + 8,192 positions (16,381 at most): GitHub's front page (a 5,681-byte head)
   is 5,681 + 8,192 = 13,873 positions, where the single 8,192-byte cap gave 8,192 with 2,511 of body. A model whose
   context is shorter must lower the caps (`Pipe(max_head=, max_bytes=)`, `NetPipe(...)`, the chat's caps) or use v3's
   paging, which bounds what is read per segment but not the head.
6. **The log**: one JSON line per exchange: target, address, the request's size and SHA-256, the response's size and
   SHA-256, the terminator, cached, error.

The chat (`tfs/chat.py` → `fetch_rt.for_chat`): a model with fetch2 gets v2's runtime; without `--fetch-allow` the net
is rebuilt with no origins (every call denied) and there is no pipe; with it, never the tests' exceptions.

## Security

The v1 model holds (the forced block is an exact function of what the runtime paged in; fetched text is untrusted;
pages cannot call tools: every response token is a reserved v2 token, a TEXT byte or a dictionary word, never a
special token; reserved tokens are only forced). What v2 changes:

| | v1 | v2 |
|---|---|---|
| what is sent | the runtime's GET for the URL | the net's bytes, in the context: the transcript shows the exact request |
| the request's origin | checked by the net, then by the runtime | the net builds the target and Host from the checked slots; the runtime checks the target again |
| redirects | the runtime's loop, re-checked | the net's: the Location's slots go through the same allowlist circuit; ≤ 3, the count in the tokens; relative and odd Locations fail |
| what the runtime can be talked into | URLs (allowlisted) | bytes: the runtime sends whatever block the net forced, to an allowlisted target only |
| the response parser | the runtime's (tern program + urllib) | the net's: a malformed response can only make the net force skips, text, or a final marker; it cannot make the net send anything (a new request needs a redirect status, a Location on the allowlist and the count) |
| caps | body bytes, page tokens, time | response bytes (= positions), time |

Still the runtime's, and so still trusted code: DNS, TCP, TLS and certificate checks, the proxy, the public-address
check, the caps, the cache. And still not covered: the truth of a page, prompt injection through allowed content (an
allowed origin that serves user content is a channel), and anything an allowed server does with the request (the path
and query are the model's).

## DNS (not done here; see [tfs_dns.md](tfs_dns.md))

**Now built as an option**: [DNS in the net](tfs_dns.md) (`--tools dns`) takes the design below: a full block of 256
byte tokens (which took the fetch v3 toy from 592 to 909 ids, still 10 bits), the query built from the checked URL,
the answer parsed with compression pointers and CNAMEs, the address chosen and checked public in the weights, the
runtime a logged UDP exchange and a pipe to the chosen address. Runtime DNS stays the default. What follows is the
analysis as v2 left it.

The stretch goal — the net building the DNS query and parsing the answer, choosing the address itself, so that the
public-address check moves into the weights — is not built. What it needs: a DNS query is binary (a 16-bit id, flags,
length-prefixed labels, type and class), and an answer has compressed names and 4- or 16-byte addresses. Represented
this way, every byte value would need a token (256, not 98), which does not fit the toy's code space (V would pass
512 and widen every tool's code, including the filesystem's net), and the answer parser needs pointer-following for
name compression (bounded, but another set of heads). The address check itself is easy in a circuit (comparisons on
four bytes: 127/8, 10/8, 172.16/12, 192.168/16, 169.254/16, 0/8, multicast, ...). So today the runtime resolves and
checks, as in v1; behind an HTTPS proxy (as in the container this was written in) the proxy resolves, and the check
is the proxy's. A v2 with DNS would have the runtime send the net's query bytes over UDP to a configured resolver and
page the answer back, the same pipe.

## The toy run

The model is v1's tuned toy (`build/tfs_fetch/tuned/step_00171`: d128 L4, the word-level tokenizer, the filesystem and
v1's fetch). It already writes `<|fetch|> https://wx.test/CITY <|fetch_end|>` for weather questions; it has to learn
to read v2's block. `tfs/fetch2_sft.py` makes one-turn sessions: the question, the call, the block forced by the spec
on the bytes the local server would send, and "the web says ..." (or "i could not get the weather in CITY ." when the
response fails). The server's responses: Content-Length (55%), chunked in two chunks split at a space (12%), a 302 to
`/w/CITY` first (8%, two request blocks), or a 404 (25%). One weather fetch is ~165 forced tokens (88 of request, ~40
of head, ~35 of body; 183 positions with the call), within the model's 256-token training window.

```sh
uv run python -m tfs.merge build/tfs_fetch/tuned/step_00171 build/tfs_fetch2/merged/step_00171 --tools fetch2 \
    --fetch-allow https://wx.test --check 3                   # V 449 -> 511, old tokens' logits bit for bit
uv run python -m tfs.fetch2_sft data --tokenizer build/tfs_fetch2/merged/tokenizer.json \
    --step build/tfs_fetch2/merged/step_00171 --out build/tfs_fetch2/sft_data --sessions 6000 --valid 200
# fs_data: build/tfs_fetch/fs_data with the merged tokenizer.json (the ids are unchanged)
TERN_DEVICE=cpu taskset -c 2,3 build/bin/hybrid_int_train train build/tfs_fetch2/tuned eval_tokens=8192 \
    sources=build/tfs_fetch2/sft_data:0.8,build/tfs_fetch2/fs_data:0.2 data=build/tfs_fetch2/sft_data \
    from=build/tfs_fetch2/merged/step_00171 tokens=900000
# copy tools.json, tfs/, fetch/, fetch2/ into the tuned step (tfs.tools.copy_tools)
uv run python -m tfs.fetch2_sft score build/tfs_fetch2/tuned/step_00220 --n 150
```

Before the fine-tune, the merged model writes the call (3 / 3), the net speaks HTTP through the pipe, and the model
then answers from nothing ("i know foggy ."): answer 0 / 2 (a 4-session smoke run). Two fine-tunes, both from the
merged step, 80% this data and 20% the filesystem's SFT data:

- **A**: 404s at 10%, 5,000 sessions (944k tokens, 146k trained), 600k tokens: 147 steps, 5.6 minutes on 2 CPU cores,
  masked val loss 0.25 (step 15) → 0.036;
- **B** (the one kept, `build/tfs_fetch2/tuned/step_00220`): 404s at 25%, 6,000 sessions (1.12M tokens, 175k
  trained), 900k tokens: 220 steps, 7.7 minutes, masked val loss 0.18 (step 22) → 0.044.

Then 150 held-out one-turn sessions each, greedy, through the whole runtime: the tool's net built for
`https://wx.test`, `Pipe` (TLS replaced by the tests' plain-TCP mapping of `wx.test:443` to the local socket server),
`parse_block`, the paging; the server answering with the same bytes as in the data:

| | A | B |
|---|---|---|
| call right (v1's call, unchanged) | 100% (122 / 122) | 100% (122 / 122) |
| answer right (the restatement, on the fetches that worked) | 96.3% (103 / 107) | 96.9% (94 / 97) |
| whole reply right | 88.0% (132 / 150) | 82.7% (124 / 150) |
| ... Content-Length / chunked / redirect / 404 | 93/93, 8/8, 2/6, 1/15 | 76/76, 13/13, 5/8, 2/25 |
| forced tokens = the spec's | 100% (20,418) | 100% (20,618) |
| positions where no tool fires, logits = the base's (reserved tokens B · nb below) | 100% (5,746) | 100% (5,744) |
| sessions whose requests at the server = the spec's request bytes | 150 / 150 (128 requests) | 150 / 150 (130 requests) |

The net never forced a wrong token, and every byte the server received was the net's. The misses are the model's:

- **404s**: the net forces `<|fetch_fail|>` right after the head, ~140 tokens after the question, and the model has to
  say which city failed; it names a frequent one ("i could not get the weather in rome .") in 23 of 25. In v1 the
  failed block was three tokens long and the city close by. The city is in the context three times (the question,
  the call, the request's path in TEXT bytes), but this toy, in 8 minutes, did not learn to fetch it from that far.
- **Redirects**: two request blocks make the transcript ~370 tokens, past the 256-token windows the model was trained
  on; 5 of 8 right in B.
- Everything with a single response that worked (Content-Length and chunked: 89 / 89 in B) was right.

The filesystem still works in B (`tfs.evaluate`, 30 held-out sessions, 108 turns): call 100%, reply 99.1%, recall
100% (50 / 50), forced 100% (347), state decoded from the net 30 / 30 — v1's numbers.

## Limits and next steps

[Fetch v3](tfs_fetch3.md) takes up several of these: the body read as HTML by a state machine in the tokens (comments, script / style, quoted `>`), numbered links and `<|follow|>`, paging, and a navigation mask.


- The parser's gaps (above): comments and script / style text, quoted `>`, most numeric entities, relative
  Locations, keep-alive, header folding (compression is refused, not decoded). Each is more circuit (a comment is a three-byte lookahead and a
  state token; script needs the tag's name at its `<`), not a different design.
- Text is ASCII only; non-ASCII bytes are skipped. Words are matched in lower case a-z 0-9 only.
- Context: the whole response is in the context, head and markup too (one position per byte, at most 16,381 bytes
  per response; the model's own window is the binding limit). A real page is mostly markup: v2 is for small,
  text-like responses (APIs returning text, plain pages), or needs a bigger context.
- DNS is still the runtime's (above). TLS is the runtime's on purpose.
- Like every tool here, the net runs in numpy beside the reference decoder, not in the compiled decoder: 29.5 ms per
  step for the toy's net in the incremental decoder (one core), 0.28 s for the teacher-forced forward of a
  183-position fetch; about 12 s per one-turn session with the hybrid and the other nets.
- Not verified here: the test file (`tests/test_tfs_fetch2.py`) was written but not run (testing is deferred to the
  user's Mac); the net builder was not compiled with ternc (its bootstrap fails in this container), so the compiled
  export being byte-identical to the interpreter's (true for v1) is unchecked; no fetch went to the real internet (the
  container's proxy blocks most hosts, and every exchange above is with a local server). Since then the net and
  the pipe have run against 11 real URLs, token-level and in-forward. On every response the net's tokens were the
  spec's, and the bytes sent were the net's on the 10 URLs where sends were observed: [tfs_io_ops.md](tfs_io_ops.md) "Real network".
