# In-forward I/O ops: a second I/O option for compiled tools

Every compiled tool so far does its I/O **at the token level** ([tfs.md](tfs.md) mounting and paging,
[tfs_fetch.md](tfs_fetch.md), [tfs_fetch2.md](tfs_fetch2.md), [tfs_fetch3.md](tfs_fetch3.md), the self-calls and the
messages). The net forces a token (`<|fs_data|>`, `<|h_send|>`), the runtime sees it between two positions, acts, and
pages the result into the net's copy head as virtual KV entries, which the next positions read. This page adds a
second option beside it: **I/O ops inside the forward pass**, memory-mapped-I/O style. Token-level I/O stays the
default; the new option is selected per decoder (`io=`), per tool (the ports it installs) and per capability.

| file | what |
|---|---|
| `tfs/io_ops.py` | the capabilities (`DiskRead`, `NetPipe`), the I/O log and its replay, the training guard, the ports (`fs_port`, `fetch2_port`), `attach` |
| `tfs/net.py` | `Decoder.ports`: a head served by a port (6 lines; empty by default) |
| `tfs/model.py` | `ToolModel.decoder(mount, tmax, io=None)`: io's ports on the merged decoder; with the fs port the mount's page-ins are off |
| `tfs/sleep.py`, `tfs/sft.py` | the guard on the training paths (`trainer`, the data builders) |
| `scripts/research_tfs_io/measure.py` | the measurements below |
| `scripts/research_tfs_io/measure_live.py` | fetch v2's op against real sites ("Real network") |
| `tests/test_tfs_io_ops.py` | the tests |

```python
from tfs import io_ops as IO
io = IO.IO(IO.DiskRead("notes.tfs"), log="io.jsonl")    # IO() holds no capability: every op denied, the op inert
d = model.decoder(mount="notes.tfs", io=io)             # the fs port on the net's copy head; no page-ins
...
d = model.decoder(mount="notes.tfs", io=IO.IO(replay="io.jsonl"))   # offline: the logged results, no I/O
IO.verify("io.jsonl")                                    # the SHA-256 chain
```

## The op

A port turns one **abs head** of a tool net into a memory-mapped device. An abs head (examples/wire/toolnet.tern,
fs_net.tern) reads the position whose base-32 digits are on three wires: those wires are the address bus, and the
nets already compute them. At every position, before the head attends:

1. if the port's **trigger wire** is 1 and the address is in the port's **region**, the head does not attend. The op
   decodes its arguments from the address, calls its capability, and writes the result into the head's output wires:
   exactly the value a hard read of the corresponding virtual entry returns (`net.virtual_kv(head, [(addr,
   payload)])`), so every wire downstream sees the same integers;
2. otherwise the head reads the context as usual (no virtual entries exist).

The result lands in the same forward pass that asked for it: latency 0, no page-in step, no request / response
tokens, no virtual KV.

**The filesystem's read port** (`fs_port`). Head `copy`; region the mounted files' virtual blocks VB + 512 k + 1 + i
(VB = 16384); trigger `last_mark`'s DATA output (the latest marker is `<|fs_data|>`: a read is being answered). The
address gives (file k, offset i); `disk.read(k, i)` returns that token of the image's file, or `<|fs_end|>` just past
its text. An overwritten mounted file's source is a context position, so its reads never hit the region and are
copied from the context as before; a deleted one never gets `<|fs_data|>`. Nothing in fs_net.tern changed: the
address, the trigger and the head are the exported net's own wires.

**Fetch v2's tape port** (`fetch2_port`, the optional network op). Head `copy` of fetch2_net.tern; its address is
VB + pos − d, d the latest `<|h_send|>`. The first position that addresses a new send's tape (the `<|h_send|>` token's
own position) runs `net.send(scheme, HOST:PORT, request bytes)`, the request block read from the context before it as
the token-level runtime reads it, and keeps the response tape for the positions after; each position's head output is
its tape window. In fetch v2 the request bytes are tokens the net forces (that is its design: the allowlist applies to
exactly what is sent), so this op removes the page-in step, not the request tokens. It is here to show the mechanism
behind the network capability. The tests run it against a local server; "Real network" below measures it against
real sites.

## Capabilities: the safety boundary

The op can only do what its capability allows, and a decoder holds none unless given. With no capability an op is
**denied** (logged, `why: no capability`) and its result is the device's "nothing": a mounted file reads as empty
(`<|fs_data|> <|fs_done|>`), a send as a refused connection (the tape `[CFAIL]`, so `<|fetch_fail|>`).

- `DiskRead(image, files=None, max_tokens=2^20)`: read-only and bounded. It reads tokens of one TFS1 image's files:
  no other path, no write, no offset past the end of a file, only the indices in `files`, at most `max_tokens` tokens
  per run. A file's text is read from disk once, on its first token (counted in the image's `reads`, as page-ins are).
- `NetPipe(allow, max_bytes=8192, timeout=10, loopback=None, max_head=8192)`: fetch v2's pipe (tfs/fetch2_rt.py), so its runtime
  checks are reused, not rewritten: an explicit non-empty allowlist (the constructor refuses an empty one), the target's
  origin on it, every resolved address public (no loopback, private, link-local, multicast, reserved), the connection
  to the checked address, a head cap and a body cap (then CUT) and a time cap. `loopback={target: port}` maps targets to 127.0.0.1
  and lifts the address check: the tests' flag, never set by the chat or any runtime. Off by default: nothing creates
  a NetPipe unless asked.

The net still applies its own rules (fetch v2's compiled allowlist, the filesystem's paths), but the boundary that
matters is the capability: it is the only code that touches the disk or the network, and it is small enough to audit.

## The I/O log

There are no tokens in the transcript for an in-forward op, so **every invocation is logged**, denied ones too. One
JSON line per op:

    {"i", "pos", "tool", "op", "args", "args_sha256", "status", "why"?, "result", "result_sha256", "prev", "sha256"}

**Status** says what happened, not only whether the capability was there: `ok` (the op ran; for `net.send` the
result's own `status` is `ok`, ended by the server, or `cut`, a cap), `denied` (no capability, or outside what it
allows: `why: no capability`, a file not in `files`, the token budget), and for the network the three ways an
exchange does not happen: `refused` (the pipe's checks said no: a non-public address, off the allowlist, not a
target), `timeout` (no byte before the time cap) and `error` (the network failed: DNS, a refused or reset
connection, TLS). A non-`ok` entry has no result (`null`) and its reason in `why`; the port then reads the device's
"nothing" (a tape `[CFAIL]`: `<|fetch_fail|>`, as token-level). The capability raises `io_ops.Failed(status, why)`;
`fetch2_rt.Pipe`'s records carry the same `status` (and `ok` / `cut` for answers). Before this, a NetPipe op the
pipe refused was logged `ok` with the refusal inside its result (found in the real-network run).

`sha256 = SHA-256(prev + canonical JSON of the entry without sha256, args and result)`, `prev` the entry before's (64
zeros first): a hash chain over the args' and the result's SHA-256s (`args_sha256`, `result_sha256`), which `verify`
recomputes from the raw values when they are present. So an edited, dropped or reordered entry breaks `verify`, and so
does a raw value that no longer matches its hash. (Logs written before `args_sha256` chained the raw values; `verify`
still accepts them.) The result itself is logged (a token id; a response's
bytes in hex), which makes **replay** possible: `IO(replay=log)` holds no capability, re-feeds the logged results in
order, and refuses (`ReplayMismatch`) any op whose position, op or args differ from the log's. A replayed run does no
I/O, needs neither the image nor the network, and gives the same tokens, the same logits and a log with the same chain
head.

**Raw logs are private.** A raw log holds whatever the servers sent, byte for byte: cookies and request ids in heads,
and whatever a page echoes back (httpbin's bodies hold the client's public IP address), as well as what the model
asked (paths, queries). Treat it like the token-level page cache: keep it with the run, do not publish it. To share
or archive the audit trail, export it hash-only:

    IO.export_hashes("io.jsonl", "io.hashes.jsonl")      # args and results dropped; their SHA-256s, statuses, chain kept
    IO.verify("io.hashes.jsonl")                         # accepted, same chain head as the raw log

The hash-only log proves which ops ran, at which positions, with which status, and commits to every argument and
result (anyone holding the raw bytes can check them against it), but it cannot be replayed.

## Never during training

A training forward pass must not touch the disk or the network: a teacher-forced batch would run every op it addresses,
and gradients would flow through whatever the outside world said. The guard:

- `with io_ops.training():` (or `@io_ops.guarded` on a function; or `TFS_IO_TRAINING=1` in the environment, for
  subprocesses) makes every live capability refuse with `IOGuardError`, at `attach` (a decoder cannot be built with
  one) and at every call (defense in depth). Replay is allowed: it does no I/O.
- It is on in `tfs/sleep.py` (`trainer` runs the tern trainer under it and sets `TFS_IO_TRAINING=1` in its
  environment; `build`, the sleep data) and `tfs/sft.py` (`build`, the SFT data).
- The teacher-forced `Net.forward` has no ports at all, and the tern trainers (`hybrid_int_train`) do not run the tool
  nets: the tools are merged beside the trained model, never inside its training forward. So the guard covers the
  Python paths that could build a decoder with a capability; the trainer cannot reach one.
- Evaluation and SFT scoring that decode with tools use token-level I/O unless given `io=`; scoring a logged run
  teacher-forced is done with `IO(replay=log)`.

## Measured

`scripts/research_tfs_io/measure.py` (runs under build/tfs_io/, 1 thread, `nice -n 10`, on a shared x86-64 Linux
container, so the timings are noisy). The fs net for V0 = 70; an image of mounted files; random sessions of reads of
mounted files (one in ten an overwrite, one a delete, one a missing path), each driven from the same model-written
tokens twice, every forced token followed: token-level (tfs/disk.py `Mount`, page-ins into the copy head) and
in-forward (`DiskRead` through the port), then once more replayed from the log.

| | small image (8 files, 20..300 tokens) | large image (32 files, 400..510 tokens) | merged decoder (4 files) | fetch v2 net op (local server) |
|---|---|---|---|---|
| sessions / positions | 6 / 7,116 | 2 / 17,052 | 3 / 1,921 | 1 call / 164 |
| forced tokens + fire bits equal to token-level | 6 / 6 sessions (and = the spec) | 2 / 2 (and = the spec) | tokens 3 / 3, logits bit for bit 3 / 3 | yes (the server got identical request bytes) |
| context positions | equal | equal | equal | equal |
| copy-head virtual KV entries, token-level / in-forward | 3,828 / 0 | 13,181 / 0 | | 59 / 0 |
| files read from disk, token-level / in-forward | 23 / 23 | 29 / 29 | | |
| ops logged (denied) | 6,410 (0) | 16,325 (0) | | 1 (0) |
| ms per step, token-level / in-forward / replay | 9.15 / 9.49 / 9.43 | 22.4 / 21.9 / 21.4 | 10.6 / 10.8 / | 16.4 / 18.9 / |
| replay identical (tokens, codes or logits, chain head) | 6 / 6 | 2 / 2 | 3 / 3 | yes, 0 connections |
| log size | 322 bytes per op | 325 bytes per op | | |

Commands: `measure.py --sessions 6 --merged`, `measure.py --sessions 2 --files 32 --text 400,510 --calls 24`,
`measure.py --sessions 1 --fetch2` (results in build/tfs_io/measure*.json).

- **Exactness**: in every session the in-forward run forces the same token with the same fire bit at every position as
  the token-level run, and both equal tfs/ref.py's spec. Through the merged decoder (a small hybrid checkpoint, the
  recipe of tests/test_tfs.py), the logits are equal bit for bit at every position.
- **Context positions**: the same. A read's text is its answer: the model has to see it, so it is forced into the
  context either way. What goes away is the copy head's virtual KV (the paged text of every file read, kept for the
  rest of the session) and the page-in step between positions.
- **Decode time**: no measurable gain. The copy head's softmax over a few thousand extra keys is small next to the
  net's ReGLU levels and its 50 other heads, and the op adds a JSON line and two SHA-256s per token read; the
  differences above (a few percent either way) are within this machine's noise. The fetch op was ~15% slower on its
  one 164-position call (a single short run, not a stable figure). The gain is structural (no virtual KV that grows
  with every file read, no page-in step), not speed, at these sizes.
- **Log / replay**: every replay was identical (tokens, codes, the chain head) with no capability.

## Real network

`scripts/research_tfs_io/measure_live.py` runs fetch v2's net (measure.py's layout, V = 511) against real sites, with
no loopback mapping, no `allow_private` and no `resolve`. The net is exported for 8 origins: `https://example.com`,
`http://example.com`, `https://www.iana.org`, `https://en.wikipedia.org`, `https://news.ycombinator.com`,
`https://www.gnu.org`, `https://github.com` and `https://httpbin.org`. Each URL ran once in each mode:

- **(a)** token-level: `Pipe(ALLOW)`;
- **(b)** in-forward: `IO(NetPipe(ALLOW), log=)`;
- **(c)** replay of (b)'s log;
- **(d)** no capability.

Then one curl of every request (b) sent, with the net's exact headers: `--http1.1 --raw`, `User-Agent: tern`,
`Connection: close`, no `Accept`, no redirects followed; curl's `-v` request lines were equal to the net's every
time. The spec (tfs/fetch2.py) ran on curl's raw bytes with the same 8192-byte cap. Socket `connect` / `sendall` /
`recv`, `getaddrinfo` and `SSLContext.wrap_socket` were wrapped to count connections and capture the bytes, with no
change to tfs/. The run was on the user's Mac (M4 Pro, shared with other jobs, `nice`, 2 threads), 2026-11-04, with no
proxy (no proxy variables, and `urllib.request.getproxies()` empty). TLS used Python's default context
(`CERT_REQUIRED`, host names checked; OpenSSL 3.6, Homebrew's CA file). 46 outbound requests in all: (a) 12, (b) 12,
curl 11, and 11 for a second (b) + (c) run that re-checks the request bytes on the wire (see the gnu.org row).

| URL | response (from b) | net ending | (b) = (c) | (a) vs (b) | request = wire | text = spec on curl | ms/step a / b / c |
|---|---|---|---|---|---|---|---|
| https://example.com | 200, chunked, 928 B | done | yes | tokens identical; raw differ in Date, Age, CF-RAY only | yes (TLS plaintext) | exact (376 chars) | 7.7 / 9.3 / 9.1 |
| http://example.com | 200, chunked (no redirect to https) | done | yes | tokens identical; Date, Age, CF-RAY | yes (plain TCP) | exact (354) | 7.6 / 9.2 / 9.1 |
| https://www.iana.org | 200, chunked, 7,429 B | done | yes | tokens identical; Date, Age, CF-RAY | yes | exact (1,650; 3 non-ASCII bytes skipped) | 14.8 / 15.8 / 15.8 |
| https://en.wikipedia.org/wiki/ternary | **429** (Content-Length 3,223, 2 Set-Cookie) | fail at the head's end | yes | tokens identical; raw differ in date, x-request-id, server-timing and the body from byte 2,985 (an id), none of it read | yes | exact (no text: failed) | 8.0 / 9.9 / 9.1 |
| https://news.ycombinator.com | 200, chunked, 8,192 B (cap) | cut | yes | **tokens differ** at 745 positions, all on body bytes 2,422..3,886: the live page's points / comment counts / ages changed | yes | differs at char 148 ("49 points ... 22 minutes ago" / "72 points ... 26 minutes ago"): the page changed, curl's body differs from byte 2,049 | 15.4 / 16.7 / 17.9 |
| https://www.gnu.org | 200, Content-Length 31,719, 8,192 B | cut | yes | **(a) timed out** (TLS, 10 s: CFAIL, `<\|fetch_fail\|>`); (b) answered | not seen: the re-check timed out too (CFAIL; 2 of 3 connections timed out) | exact (2,531; curl's body = (b)'s byte for byte) | 93 (the timeout) / 17.6 / 16.5 |
| https://github.com | 200, chunked, head **5,681 B** (3 Set-Cookie, CSP), 8,192 B | cut | yes | tokens differ at 844 positions on bytes 5,680..7,296 (ETag, cookies, request id, per-request nonces in the HTML) | yes | exact (851) | 15.5 / 16.8 / 16.9 |
| https://httpbin.org/get | 200, Content-Length 174 | done | yes | tokens identical; date | yes | exact (154) | 7.3 / 8.9 / 10.0 |
| https://httpbin.org/redirect-to?url=https://example.com | 302, Location https://example.com, then 200 chunked | `<\|h_redir1\|>`, second request, done | yes | tokens identical; date / Date, CF-RAY | yes (both sends) | exact (354) | 8.6 / 9.6 / 9.4 |
| https://httpbin.org/stream/3 | 200, chunked, 730 B | done | yes | tokens differ (409 positions): the same 3 JSON lines **chunked differently** per request (741 / 730 B; curl's first chunk 0x10e, (b)'s 0x195) | yes | exact (405); the tokens differ only in the framing | 7.7 / 9.3 / 8.8 |
| https://httpbin.org/gzip | 200, Content-Length 150, **Content-Encoding: gzip** (never asked) | done | yes | tokens identical; date | yes | exact (41 characters of noise) | 7.5 / 9.3 / 8.5 |

In every row:

- **The net equals the spec on its own bytes.** In 22 of 22 live runs ((a) and (b) on every URL), the net's tokens
  were exactly `Spec` driven by the bytes that run received. Where (a) and (b) differ, it is because the servers sent
  different bytes; the net is not at fault.
- **Status, framing and redirects** agreed with an independent reading by `http.client` in 11 of 11 cases: status,
  Content-Length vs chunked vs EOF, whether the body was complete inside the tape, and the Location. Content-Length,
  chunked (upper- and lower-case hex, real chunk splits) and to-EOF framings were all seen, and lower-case header
  names (httpbin, Wikipedia) were parsed right.
- **Replay**: 20 of 20 replays (the 11 above and the 9 re-check runs) were identical token for token, with equal
  chain heads, 0 connections and 0 DNS lookups. `IO.verify` passed on every log, and one hex digit changed in a logged
  body made it fail (`entry 0: result hash`) every time.
- **No capability**: `<|fetch_fail|>` right after `<|h_send|>`, 0 connections, the op logged `denied: no capability`.
- **Request bytes**: the bytes on the socket (for https the plaintext into `SSLSocket.sendall`) were the net's
  request block, byte for byte, in one `sendall` per request. This was checked for 10 of 11 URLs; www.gnu.org could
  not be checked, because the TLS handshake timed out before anything was sent. For the one-response URLs, the tape
  was a prefix of the bytes received.
- **TLS**: TLS 1.3 everywhere, with these certificate subjects (issuer): example.com (Cloudflare TLS Issuing ECC CA 3,
  SSL Corporation), www.iana.org (WE1, Google Trust Services), *.wikipedia.org (YE2, Let's Encrypt),
  news.ycombinator.com (YE1, Let's Encrypt), wildebeest1p.gnu.org (YR1, Let's Encrypt), github.com (Sectigo Public
  Server Authentication CA DV E36), httpbin.hbin.postmanlabs.com (YE1, Let's Encrypt). Every resolved address was
  public. Examples: example.com 104.20.23.154 / 172.66.147.243, www.iana.org 104.18.24.232, en.wikipedia.org
  208.80.154.224, news.ycombinator.com 209.216.230.207, www.gnu.org 209.51.188.116, github.com 140.82.114.3 / .4,
  httpbin.org several AWS addresses.

**Negative checks** (no outbound request):

- `https://notallowed.invalid/x` gets `<|fetch_deny|>` from the net in (a) and (b): no request block, no op logged,
  0 DNS lookups, 0 connections.
- A second net, built only for this check, allows `http://localhost` and `http://127.0.0.1` as well. The net writes
  the request for both, and `Pipe` and `NetPipe` refuse both **by resolved address**: `getaddrinfo`, then the
  public-address check ("localhost resolves to a non-public address (::1, 127.0.0.1)"; "127.0.0.1 resolves to ...").
  0 connections, and the net forces `<|fetch_fail|>`.
- Under `with IO.training():` the live NetPipe raised `IOGuardError` both in the forward pass (`net.send in a training
  forward`) and at `check_guard`, with 0 connections.

**What real servers did that the test server never does:**

- **Compression without being asked.** httpbin.org/gzip sends `Content-Encoding: gzip` even though the request has no
  `Accept-Encoding`. The net frames the response right (`done`), but reads the compressed bytes as text: 68 non-ASCII
  and 41 control bytes skipped, 41 printable characters of noise given to the model. The net neither decodes nor
  refuses `Content-Encoding`. That was a gap, matching the spec. **Fixed since**: the request now asks
  `Accept-Encoding: identity`, and a `Content-Encoding` other than identity is `<|fetch_fail|>` at the head's end
  ([tfs_fetch2.md](tfs_fetch2.md) "Compressed responses are refused"); measure_live.py checks it on httpbin.org/gzip.
- **The fixed User-Agent gets refused.** Wikipedia answers `User-Agent: tern` with 429 (its policy wants a descriptive
  agent), so the `/wiki/ternary` → `/wiki/Ternary` redirect was never served. Had it been, its Location has an upper
  case letter, outside the URL characters, and the net's rule is `<|fetch_fail|>`, not a follow. **Fixed since**:
  the User-Agent is configurable and baked into the net (`--fetch-agent`; the default `tern-fetch/0.1
  (+https://ternary.dev)` is a placeholder: ternary.dev is not owned yet, and Wikipedia wants a working contact), and
  upper case, `%XX` escapes and fragments are URL characters ([tfs_fetch2.md](tfs_fetch2.md) "User-Agent", "URLs").
- **Chunked even with `Connection: close`** (Cloudflare, HN, GitHub, httpbin's stream), and **chunk boundaries that
  change between two identical requests** (httpbin's stream): the token streams differ while the text is the same.
- **Huge heads**: GitHub's 5.7 KB of headers (cookies, CSP) leave 2.5 KB of the 8,192-byte cap for the body.
  **Fixed since**: the head has its own cap (`max_head`, 8192 by default) apart from the body's (`max_bytes`), so
  GitHub's page now delivers 8,192 bytes of body, at a context cost of one position per byte, head included
  ([tfs_fetch2.md](tfs_fetch2.md) "The runtime"). Cookies
  (Wikipedia 2, GitHub 3) were set and never sent back: the net's request has a fixed shape with no Cookie header.
- **Connection: close was honoured everywhere.** Every response ended by EOF or by the byte cap; none hit the time
  cap. Two of three TLS handshakes to www.gnu.org timed out at 10 s, a real CFAIL: the net forced `<|fetch_fail|>`.
- **http://example.com does not redirect** to https; it serves the same page over plain TCP.
- **Non-ASCII text dropped**: 3 bytes on www.iana.org (skipped, as specified). Pages are mostly markup and inline
  CSS / JS, which v2 keeps as text (a known gap of v2, which v3 addresses).
- **The log holds what the server echoed.** httpbin's bodies contain the machine's public IP address, so an I/O log
  (like the token-level cache) is as sensitive as the responses themselves.
- **Runtime refusals are logged as `"status": "ok"`.** A NetPipe op the pipe refused (a private address, a timeout)
  is logged with `status: ok`, the refusal in `result.error` and `term` CFAIL. Only a missing capability logs
  `denied`. The audit trail is complete, but a reader filtering on `status` misses refusals. **Fixed since**: such an
  op is logged `refused`, `timeout` or `error` ("The I/O log"), and `IO.export_hashes` writes a log without the raw
  bytes.

**Timing** (noisy: shared machine). In-forward runs at 8.7..17.6 ms per step against 7.3..15.5 for token-level,
about 1..2 ms slower on every URL. Replay costs the same as in-forward. Per step, the port builds the tape window's
virtual-KV value at every position, where the token-level path stacks the tape once.

No bug was found in tfs/: nothing in io_ops.py, fetch2*.py or the net changed. One bug in the script's own
instrumentation was fixed: its wire events were not reset between URLs, which voided its first request-bytes check
after the first two URLs. The re-check run above replaced those results.

## Trade-offs

| | token-level I/O (default) | in-forward I/O ops |
|---|---|---|
| audit trail | in the transcript: the call, the request (fetch v2) and the response are tokens anyone reading it sees | in the I/O log: every op with its args and result, hash-chained; the transcript shows only what the net forced from the results |
| purity / reproducibility | the transcript is the record: re-running it with the same paged entries reproduces the run | the forward pass is impure (it reads the world); reproducible offline only by replaying the log, which is therefore mandatory |
| training risk | none from the runtime (it is outside the forward; training data holds the tokens) | a training forward could do I/O: needs the guard (`training()`, `TFS_IO_TRAINING`), and nets with ports must never be trained through |
| speed / context | a page-in between positions; the paged text stays in the copy head's KV for the session | no page-in, no virtual KV; the same context positions for reads (the answer is forced either way); per-op logging cost; decode time measured the same within noise |
| where the safety boundary lives | the net (compiled allowlist, silence proofs) and the runtime's checks between positions | the capability object (`DiskRead`, `NetPipe`): the only code that touches the disk or the network |
| failure modes | visible: a refused call is a token (`<|fetch_deny|>`, `<|fs_none|>`) | silent in the transcript: a denied op reads as empty / refused; only the log says why |

**Recommendation.** Keep token-level I/O for anything that leaves the machine: network calls belong in the transcript,
where a reader (or a reviewer of the model's behaviour) sees what was asked and what came back, and where no forward
pass is impure. Use in-forward ops for local reads, where the data is already ours and immutable for the run (a pinned
image, a fetch cache): `DiskRead` gives the same tokens with no virtual KV and no page-in, the log makes the run
replayable, and the capability bounds it to one image's files.

## What is left

- The fetch cache (tfs/fetch_rt.py `PageCache`, a TFS1 image) is the natural second `DiskRead` user: v1's copy head
  over a cached page, served by the port instead of paging. Not done here.
- The chat backend (tfs/chat.py) does not offer `io=` yet (a `--fs-io` flag would be one line in the decoder call and
  the log path per conversation).
- Ports exist only in the Python decoders (tfs/net.py); the compiled tern decoders do not have them.
- The log is one line per token read (~300 bytes): a read of a 500-token file is ~150 KB of log. A per-read entry
  (file, offset range, the text's SHA-256) would be smaller, at the cost of a coarser replay check.
