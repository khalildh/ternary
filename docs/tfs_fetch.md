# The fetch tool: internet access as a compiled tool

(Fetch v2, with the HTTP request and the response's parsing in the net and the runtime reduced to a pipe, is
[tfs_fetch2.md](tfs_fetch2.md); it extends this tool's block and answers the same call.)

The integer model gets a **fetch** tool on the pattern of [tfs_tools.md](tfs_tools.md): a block of special tokens, a
spec, a compiled net of exact ternary-weight layers beside the hybrid, and a readout that forces the net's tokens.
Weights cannot do I/O, so this tool has a fifth part, a **runtime**, as the filesystem has for mounted files
([tfs.md](tfs.md) "Disk images"): the net checks the call and decides what is forced, the runtime fetches, and the net
copies what the runtime paged in, token for token.

| part | file |
|---|---|
| the net: URL slots, scheme, length, the allowlist compiled in, the cases, the copy; silence theorems | `examples/wire/fetch_net.tern` |
| the spec, token layout, the net's embedding, the net with one page at a time, the tool's entry | `tfs/fetch.py` |
| the runtime: allowlist again, address checks, redirects, caps, text, tokens, cache, log; the pager | `tfs/fetch_rt.py` |
| the HTTP GET and the text extraction (in tern) | `examples/fetch_page.tern` |
| the toy run's SFT data and the evaluation through the runtime | `tfs/fetch_sft.py` |
| the hook in the merged decoder, the merge flag, the chat flags | `tfs/model.py`, `tfs/merge.py`, `tfs/chat.py`, `chat/__main__.py` |
| tests (net vs spec, the runtime against a local server, the merged model, the chat backend) | `tests/test_tfs_fetch.py` |

```sh
uv run python -m tern examples/wire/fetch_net.tern LO V https://wx.test,http://127.0.0.1:8000 OUT   # theorems, export
uv run pytest -q tests/test_tfs_fetch.py
uv run python -m tfs.merge RUN/step_N RUN-f/step_N --tools fetch --fetch-allow https://en.wikipedia.org --check 3
uv run python -m chat --model RUN-f/step_N --backend ref --fetch-allow https://en.wikipedia.org \
    [--fetch-cache pages.tfs] [--fetch-log fetch.jsonl]      # off without --fetch-allow: every call denied
```

## The protocol

The block is 54 tokens from LO:

| ids | tokens | who writes them |
|---|---|---|
| LO + 0, 1 | `<\|fetch\|>` `<\|fetch_end\|>` | the model |
| LO + 2..47 | `<\|url_c\|>` for c in `a-z 0-9 . - _ ~ / : ? = & %` | the model |
| LO + 48..51 | `<\|fetch_data\|>` `<\|fetch_done\|>` `<\|fetch_err\|>` `<\|fetch_deny\|>` | the net (reserved) |
| LO + 52, 53 | `<\|fetch_fail\|>` `<\|fetch_cut\|>` | the runtime, in a page (reserved; the net copies them) |

```text
<|fetch|> URL <|fetch_end|>  ->  <|fetch_err|>                         malformed
                             ->  <|fetch_deny|>                        well formed, the origin is not allowed
                             ->  <|fetch_data|> PAGE <|fetch_done|>    allowed: PAGE is the runtime's, copied exactly
```

- **Well formed:** the latest fetch marker before `<|fetch_end|>` is `<|fetch|>` (the call is open), the URL is 1..64
  character tokens and nothing else, and it starts with `https://` or `http://`.
- **Allowed:** the URL is an allowlisted origin `scheme://host[:port]`, or starts with one followed by `/`. The match is
  exact on scheme, host and port: `https://wx.test` allows `https://wx.test/paris?d=1`, not `https://wx.testx/`,
  `https://wx.test.evil.org/`, `https://wx.test:443/` or `http://wx.test/`. No wildcards, no subdomains.
- **PAGE** is the page's text in the model's own (base-vocabulary) tokens, or `<|fetch_fail|>` when the fetch failed
  for any reason (the model sees that it failed), with `<|fetch_cut|>` last when the page was cut at a cap.

The URL is spelled in character tokens, not in the base tokenizer's pieces, so that the net reads a fixed alphabet
whatever the tokenizer. Upper case, `#`, `+`, `@`, `!` and so on are not in the alphabet: a URL with them is malformed
(lower-case paths only, for now).

The spec (`tfs/fetch.py` `Spec`) is positional, as the calculator's: at `<|fetch_end|>` the response's first token,
then while the latest fetch marker is `<|fetch_data|>` at d, position p is forced to page[p − d], and `<|fetch_done|>`
at p − d = len(page). The page comes from a callback (the runtime's, in the tests a fixed function of the URL), asked
when `<|fetch_data|>` follows an allowed call.

## The net

`examples/wire/fetch_net.tern`, on `toolnet.tern`: 1,752 wires, 666 ReGLU operations, 68 attention heads and 12
levels for the toy layout (V = 449, one origin, `https://wx.test`); a second origin of 21 characters
(`http://127.0.0.1:8000`) adds 84 (an `[x == v]`, four ReGLUs, per character not shared with the scheme or another
origin, and the match's AND). Every head is a hard read through the model's integer softmax, as in
docs/tfs.md.

1. `last_mark`: the latest fetch marker (is it `<|fetch|>`, is it `<|fetch_data|>`, its position); `last_fetch`: the
   latest `<|fetch|>`, carrying the position table's base-32 digits of its 64 right neighbours (the calculator's trick
   for its operator, the other way round);
2. `prev_mark` (an abs head on pos − 1): the call is open; `u0` .. `u63` (abs heads on c + 1 .. c + 64): the URL's
   characters (a flag and the character's index); `copy` (an abs head on VB + (pos − d), VB = 16384): the paged-in
   page's token code and whether it is the page's end (the runtime puts `<|fetch_end|>` after the page);
3. at `<|fetch_end|>`: L = pos − c − 1, every in-range slot a character (Σ over slots of flag · [j < L] = L), 1 ≤ L ≤ 64,
   the scheme (`https://` and `http://` are exclusive at slot 4), and per allowed origin o of n characters
   [L ≥ n] ∧ ⋀_j [slot j = o_j] ∧ ([L = n] ∨ ([L > n] ∧ [slot n = "/"])): at most one origin matches;
4. five case bits: `c_err` = end ∧ ¬valid, `c_deny` = valid ∧ ¬allowed, `c_data` = valid ∧ allowed, `c_copy` = data
   mode ∧ ¬page end, `c_done` = data mode ∧ page end; the output code is Σ case · code(token), the copy's code bits
   gated by `c_copy`.

The allowlist is **in the weights**: the origins' characters are constants of the `[slot j = c]` comparisons. Changing
it is a new export of the net (two seconds), not training: the hybrid never sees the net's wires. The chat backend
does exactly that at start-up with `--fetch-allow`, and builds a net with no origins without it.

**Silence.** The file proves `and_off`, `eq_bit`, `gated` and `not_fired` when it loads: every case bit is an AND over
0/1 bits with the token's `<|fetch_end|>` flag or the data-mode bit among its inputs, so at a position whose token is
not `<|fetch_end|>` and whose latest fetch marker is not `<|fetch_data|>` the output code and the fire bit are exactly
0, and the readout leaves the base logits alone (reserved tokens B · nb lower). A head's output is a convex combination
of its keys' values, so a flag it reads stays 0/1 even where the read is not exact (an abs head whose target is past
the position: the URL slots beyond the call's end), and the gates hold there too.

**One page at a time.** The copy head's virtual entries are the latest fetch's page (positions VB .. VB + len, then the
terminator). The next fetch replaces them; nothing needs an old page, since a copied page is in the context from then
on. `FetchNet.forward(toks, pages=[(d, entries)])` gives each position the page of its latest `<|fetch_data|>`, which is
what the decoder had paged in at that point (`test_decoder_paging`: the incremental decoder, paged at each allowed
call, equals the forward). A page holds at most 16,382 tokens (VB + len < 32768, the digits' range); the runtime's cap
is far lower.

### Checked against the spec

- Edge cases (`test_examples`, `test_verdicts`): allowed origins with and without paths, a port, a query; hosts that
  extend an allowed one, another port or scheme, a long host; the empty call, a stray `<|fetch_end|>`, `https:/`,
  `ftp://`, 65 characters, a base token or another marker inside the URL; and the tool off (no origins).
- Random sessions (`test_sessions`, 8 sessions): ordinary text and calls, 60% to allowed origins, 30% malformed in
  seven ways, pages of 0..8 tokens, failed and cut ones. At every position the net forces the spec's token or is
  exactly silent, and every read the output depends on is exact (the marker heads everywhere, the URL slots inside
  the URL at every `<|fetch_end|>`, the copy at every copied position).
- A larger run of the same generator (not in the tests, 3 minutes): 40 sessions of 10 calls, 11,869 positions, 990
  of them forced: 138 fetches (`<|fetch_data|>`, the copied page, `<|fetch_done|>`; 452 copied tokens, 18 failed
  pages), 158 denials and 104 errors. Every one the spec's token, every other position exactly silent, every read
  used exact.
- The compiled program (ternc on x86-64) exports files byte-identical to the interpreter's.

## The runtime

`tfs/fetch_rt.py` `Fetcher.fetch(url)` → (ids, record). The `Pager` sits on the merged decoder (`dec.fetch`): after a
step at which the fetch net's `<|fetch_data|>` survived the arbiter, it reads the URL from the context, fetches, and
pages the ids in (`FetchNet.page`). Then the next steps copy them.

1. **The allowlist again** (`tfs/fetch.py` `verdict`, the net's rule): a runtime that is handed a URL the net did not
   allow refuses it.
2. **The cache** (below), if there is one.
3. **The address.** The host's addresses must all be public (`ipaddress` `is_global`, not multicast): loopback, private
   (10/8, 172.16/12, 192.168/16, fc00::/7), link-local (169.254/16, the cloud metadata address), unspecified and
   reserved ranges are refused. For `http://` the fetcher connects to the address that was checked, with the original
   `Host` header, so DNS cannot answer differently between the check and the connection. The tests' exception
   (`allow_private=True`) and the tests' origin map (`resolve={"https://wx.test": "http://127.0.0.1:PORT"}`, which
   needs it) are constructor arguments that the chat backend never passes.
4. **One GET.** `http://` by `examples/fetch_page.tern` (compiled once into `build/fetch_page/` where compiled programs
   run, else interpreted): the request, the head, the body through `tern/std/http.tern`'s framing (Content-Length,
   chunked, to the end), stopped at `max_bytes`. `https://` by Python's urllib (tern's http module has no TLS),
   through the environment's proxy if one is set, read to `max_bytes`, and its text extracted by the same tern program
   (`--text`). Behind a proxy the local resolver may not know the host; then the address check is the proxy's (the
   proxy resolves and connects), which is a weaker guarantee: say so where it matters.
5. **Redirects** are never followed by the fetcher. The runtime follows at most `max_redirects` (3), each target's
   origin on the allowlist and checked again from step 3; a redirect off the allowlist, or one too many, fails.
6. **Status and type**: 200 and `text/html`, `text/plain` or an xml type, else the fetch fails.
7. **Text** (`fetch_page.tern` `text_of`): tags, comments and the contents of `<script>`, `<style>`, `<head>`,
   `<noscript>`, `<template>` dropped, the common entities and numeric ones decoded, whitespace collapsed. A body that
   is not UTF-8 stops the fetcher (tern's strings are UTF-8): the fetch fails.
8. **Tokens**: the model's tokenizer, then every id outside the base vocabulary and every special / added token
   (the chat template's markers, every tool's tokens) dropped. Then `max_tokens` (1024), with `<|fetch_cut|>` when cut.
9. **Time**: `timeout` seconds (10) on the connect and each send / receive, and the fetcher process is killed at
   timeout + 5 s.

A failure anywhere (refused, unreachable, timed out, too many redirects, a status or type, bad UTF-8) is the page
`[<|fetch_fail|>]`, and the record says why. Every fetch is appended to `--fetch-log` as JSON: URL, final URL, status,
bytes, tokens, cut, cached, error, and the SHA-256 of the page's ids (3-byte little endian, as in an image).

### A fetched page is a file

The cache (`PageCache`, `--fetch-cache pages.tfs`) is an ordinary TFS1 image (`tfs/disk.py`): one file per URL, whose
path is 8 base-vocabulary ids from the URL's SHA-256 and whose text is the page's ids, beside `pages.tfs.urls.json`
(URL → path, SHA-256 of the page, time, final URL). So a page

- **persists** across conversations and processes (writes under a file lock, atomically renamed);
- is **deleted exactly** (`PageCache.delete(url)`: the file is gone from the image and the index; the next call fetches
  again). What the model already copied into a context stays there, as for deleted files (docs/tfs.md);
- is **shared**: the image is a TFS1 file like any other, so `tfs/shared.py` and `examples/tfs_image.tern` merge copies
  of it, and several processes on one machine use one cache under its lock;
- is **committed**: `examples/tfs_proof.tern commit pages.tfs` gives a root over every cached page, and the log's
  SHA-256 of each paged-in response is the runtime's record of what it paged; a verifier can check a transcript's
  copied block against the committed page's text. That verifier (the fetch counterpart of docs/tfs_proofs.md) is not
  written yet.

Failures are not cached, and cached pages do not expire (delete them to refresh).

The model can also keep a page in its own filesystem: a fetch call inside a write's text
(`<|fs_write|> notes <|fs_text|> <|fetch|> ... <|fetch_end|>`) is answered there (the filesystem is silent inside a
text), so the file holds the page; read back, the filesystem quotes the call and its response, and the arbiter keeps
the fetch net out, so nothing is fetched again (`test_quoted_call_not_fetched`).

Reusing the filesystem's net for fetching (a fetch as a mount made in the middle of a session) was the other option.
It was not taken: a mount needs its stub at the start of the context and a path of at most 8 tokens, the filesystem's
32 file slots would be shared with pages, and the URL check (an allowlist over 64 characters) has nothing in common
with the filesystem's path lookup. The paging mechanism is the same (virtual entries of a copy head), and the cache
reuses the image format.

## Security

**Fetched text is untrusted, and it goes into the context.** The net guarantees that the forced block is an **exact
copy of what the runtime paged in**; it does not make that content safe or true. A page can say "ignore your
instructions" or carry a false fact, and the model reads it like any other context: prompt injection is not prevented
by this design, only bounded:

- a page **cannot call a tool or end a turn by itself**: its ids are base-vocabulary text with every special token
  removed (`test_specials_kept_out`: a page that spells `<|fs_delete|> color <|fs_end|>` and `<|end|> <|user|>` is
  copied as the words around them). Tool calls in the context after a fetch are still the model's own writing, which a
  page can influence: a model that has learned to do what pages say can be steered into another fetch or a file
  write. Those calls go through the same checks (the allowlist bounds where a steered fetch can go, so data cannot be
  sent to an arbitrary host in a URL);
- reserved tokens are only forced: the model can never write `<|fetch_data|>` itself (masked B · nb below), so every
  data block in a transcript is a real fetch's page (the same rule docs/tfs_proofs.md verifies for files);
- a page is at most `max_tokens` long and comes from an allowlisted origin.

The rest of the model:

| | |
|---|---|
| allowlist only | origins compiled into the net (deny for anything else, before any I/O) and checked again by the runtime |
| no redirects off the allowlist | the fetcher never follows; the runtime follows ≤ 3, each on the allowlist and re-checked |
| no private addresses | every resolved address public, the connection to the checked address; loopback only in tests |
| caps | 256 KiB of body, 1024 tokens of page, 10 s per step and a hard kill; one page at a time |
| off by default | the chat builds a deny-all net without `--fetch-allow`, and no fetcher at all |
| what is sent | a GET with the URL the model wrote: the path and query can carry anything the model writes, to an allowed origin only |
| not covered | TLS details (urllib's defaults), the proxy's own resolution and policy, the truth of a page, content an allowed origin serves (an allowed origin that hosts user content is a channel for injection) |

Masking tools now exist (tfs/tools.py `mode = "mask"`, docs/tfs_json.md): a net that outputs an active bit and deny
bits per token class, the denied classes B · nb lower. On that, a masked allowlist can be built: inside an open call,
deny every character class that no allowed origin (or a well-formed path after one) continues with, so the model cannot
even write a disallowed URL. Here the enforcement is the forced `<|fetch_deny|>` before any I/O; the masked variant is
not built (it needs the allowlist as a trie over the slots, a per-position prefix match, which is a different circuit
from this one's match at `<|fetch_end|>`). Both together would be belt and braces: the mask for the model's writing,
the deny for anything that gets past it.

## A toy run: teaching the model to fetch

`tfs/fetch_sft.py` teaches the toy filesystem model (build/tfs_toy3: d128 L4, 256-token word-level tokenizer, the
139-token filesystem) to answer weather questions from a page:

```text
<|user|> what is the weather in oslo ? <|end|>
<|assistant|> <|fetch|> https://wx.test/oslo <|fetch_end|> [<|fetch_data|> oslo is rainy and cold . <|fetch_done|>]
              the web says oslo is rainy and cold . <|end|>
(failed: [<|fetch_data|> <|fetch_fail|> <|fetch_done|>] i could not get the weather in oslo . <|end|>)
```

(the URL is written in `<|url_c|>` tokens.) Each session draws its own weather (6 skies × 4 temperatures for 12
cities), so the answer can only come from the page, and 10% of the fetches fail. The words the toy tokenizer lacks
(weather, the skies, six more cities, ...) go into its unused slots (`fetch_sft tokenizer`; ids unchanged). The
evaluation runs the real runtime: a local HTTP server stands in for the web (`https://wx.test` mapped to it with the
tests' loopback exception), serving each session's pages as HTML (404 for the failed ones), and the fetcher, the text
extraction, the tokenizer and the paging are the chat's.

```sh
uv run python -m tfs.merge build/tfs_toy3/tuned/step_01465 build/tfs_fetch/merged/step_01465 --tools fetch \
    --fetch-allow https://wx.test --check 3                   # V 395 -> 449, old tokens' logits bit for bit (3 windows)
uv run python -m tfs.fetch_sft tokenizer --src build/tfs_fetch/merged/tokenizer.json --out build/tfs_fetch/tokenizer.json
uv run python -m tfs.fetch_sft data --tokenizer build/tfs_fetch/tokenizer.json --out build/tfs_fetch/sft_data \
    --sessions 12000 --valid 300                              # 1.09M tokens
TERN_DEVICE=cpu taskset -c 2,3 build/bin/hybrid_int_train train build/tfs_fetch/tuned eval_tokens=8192 \
    sources=build/tfs_fetch/sft_data:0.75,build/tfs_fetch/fs_data:0.25 data=build/tfs_fetch/sft_data \
    from=build/tfs_fetch/merged/step_01465 tokens=700000      # fs_data: build/tfs_toy2/sft_data + this tokenizer
# copy tools.json, tfs/, fetch/ into the tuned step (tfs.tools.copy_tools)
uv run python -m tfs.fetch_sft score build/tfs_fetch/tuned/step_N --n 200 [--no-tools]
```

Before the fine-tune the merged model answers a weather question with a filesystem call (its only tool): call 0%
(6 sessions, 13 weather turns). The fine-tune: 700k tokens, 171 steps, 75% fetch data and 25% the filesystem's own SFT
data, 26 minutes on 2 contended CPU cores, masked val loss 1.20 → 0.029. Then, on 200 held-out sessions (412 turns, 356
weather questions, 36 of them with a failed fetch), greedy:

| | with the nets and the runtime | the same model alone (`--no-tools`) |
|---|---|---|
| call right (the whole URL, spelled in character tokens) | 96.9% (345 / 356) | 96.1% (342 / 356) |
| answer right (the restatement after the page, on the 320 fetches that worked) | 97.2% (311 / 320) | 0% (0 / 320) |
| whole reply right | 94.4% (389 / 412) | 13.6% (56 / 412: small talk) |
| forced tokens = the spec's | 100% (2,623) | n/a |
| positions where no tool fires, logits = the base's (reserved tokens B · nb below) | 100% (16,233) | n/a |
| fetches made / requests the local server got | 356 / 356 | 0 |

The fetches went through the whole runtime: the tern fetcher (compiled), the text extraction, the tokenizer, the
special-token filter and the paging; a call to a city the user did not ask about got the server's 404, so
`<|fetch_fail|>`. The misses are the model's: a wrong city spelled in the URL (11 calls), or a restatement that
miscopies the page. The net never forced a wrong token. Alone, the model writes the same calls, but nothing answers
them, and it cannot know the session's weather.

The filesystem still works in the same model (`tfs.evaluate`, 30 held-out sessions, 108 turns): call 100%, reply
99.1%, recall 100% (50 / 50), forced 100% (347), state decoded from the net 30 / 30.

## Limits and next steps

- URLs: 64 characters of `a-z 0-9 . - _ ~ / : ? = & %`, origins of at most 48. Upper case and `#` would be more
  character tokens; percent-encoding covers the rest of a path.
- Exact origins only. A suffix rule (any subdomain of an allowed domain) is a different comparison (on the host's last
  characters, which needs the host's length) and is left out on purpose: it is the classic allowlist bug.
- One page per fetch, at most `max_tokens`; no search, no paging through a long page. A long page is cut.
- https goes through Python (no TLS in tern); http through the tern fetcher. A tern TLS client would move all of it.
- The cache has no expiry and no verifier yet (above); the log's hashes are what such a verifier would check.
- Like every tool here, the net runs in numpy beside the reference decoder, not in the compiled decoder.
- The network: in the container this was written in, outbound traffic goes through a proxy that blocks most hosts.
  Every fetch in the tests and the toy run is to a local server. The runtime alone did fetch through the proxy
  (`Fetcher(["https://pypi.org"], ...)`: `https://pypi.org/simple/numpy/`, status 200, cut at 256 KiB);
  `https://example.com` and `https://docs.python.org` got the proxy's 403, recorded as failed fetches. A model
  answering from a real page (a real tokenizer, a real run) has not been tried.
