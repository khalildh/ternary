# DNS in the net

[Fetch v1](tfs_fetch.md) .. [v3](tfs_fetch3.md) leave name resolution to the runtime: `getaddrinfo`, then "every
address public" (tfs/fetch_rt.py `public_address`), then the connection. The `dns` tool moves DNS into a compiled net:
at an allowed call the net builds the DNS query from the URL it checked, parses the answer the runtime pages back,
**chooses the address and checks that it is public in its weights**, and the runtime connects fetch's request to
exactly that address. What stays outside is the exchange: one datagram out to one configured resolver, one back
(and, for a truncated answer, the same query again over TCP to the same resolver), logged capabilities that refuse
under the training guard. With fetch v2 merged, a redirect to another allowed host is resolved in the net too.

It is an option. A model gets the tool only with `tfs.merge --tools dns`, and it resolves in the net only when a
resolver is configured; otherwise its net is rebuilt with no origins (it never fires) and the fetch runtime resolves
as before. **Runtime DNS stays the default.**

| part | file |
|---|---|
| the net: verdict, query, answer parse, names, address choice and check, the copy of the call; silence theorems | `examples/wire/dns_net.tern` |
| the spec (the net's meaning, position by position), an independent reference resolver, the query encoder, the address tables, the layout, the embedding and tape, the tool's entry | `tfs/dns.py` |
| the runtime: `DnsUdp` / `DnsTcp` (the capabilities), `DnsPipe` (fetch v2's pipe to the chosen address), `Pager`, `enable`, `for_chat` | `tfs/dns_rt.py` |
| the fuzz (net vs spec; the spec vs the reference and dnspython), hand-made cases, a stub DNS server, the live check | `tfs/dns_fuzz.py` |
| the toy fetch model with vs without DNS in the net, the private-address refusal, a cross-host redirect, TCP | `tfs/dns_eval.py` |
| against a real resolver: UDP, TCP, a cross-host redirect (`--dns`) | `scripts/research_tfs_io/measure_live.py` |
| against the real resolver: UDP, TCP, AAAA, replay, private answers, the run of "Real network" | `scripts/research_tfs_io/measure_live3.py --dns` |
| the merge (`--tools dns`), the kind, the chat hand-over | `tfs/merge.py` `dns_config`, `tfs/tools.py`, `tfs/fetch_rt.py` `for_chat` |
| tests | `tests/test_tfs_dns.py` |

```sh
uv run python -m tfs.merge RUN3/step_N RUN4/step_N --tools dns --check 3      # on a fetch v3 (or v2) step
uv run python -m tfs.dns_fuzz NET_DIR --cases                                 # the hand-made answers
uv run python -m tfs.dns_fuzz NET_DIR --sessions 60 --calls 4 --seed 2        # random and adversarial answers
uv run python -m tfs.dns_fuzz NET_DIR --live --sessions 10                    # decoder + DnsUdp + a stub on 127.0.0.1
uv run python -m tfs.dns_eval RUN4/step_N --mode dns|runtime|private|redirect|tcp --n 12   # the toy model
uv run python scripts/research_tfs_io/measure_live.py --dns --out build/tfs_dns_live [--dns-step RUN4/step_N]
TFS_DNS_RESOLVER=127.0.0.53 uv run python -m chat --model RUN4/step_N --backend ref --fetch-allow https://example.org
uv pip install dnspython                                                       # optional: the second oracle
```

## The transcript

```text
<|fetch|> https://wx.test/oslo <|fetch_end|>                                   the model (v1's call, unchanged)
<|d_q4|> 00 1d 01 00 00 01 00 00 00 00 00 00 02 77 78 04 74 65 73 74 00 00 01 00 01 <|d_send|>
                                                                               forced: the A query, byte tokens
<|d_hdr|> x11 <|d_hend|> <|d_ql|> <|d_qc|> <|d_qc|> <|d_ql|> <|d_qc|> x3 <|d_qz|> <|d_qt|> x4
                                                                               forced: header, question (= the query's)
<|d_np0|> <|d_nq|> <|d_rr1|> <|d_f|> x8 <|d_ra|> <|d_a|> x3 <|d_ap|>          forced: record 1: C0 0C, A IN, TTL, 4
<|d_ip4|> 5d b8 d8 22 <|d_go|>                                                 forced: the chosen address
<|fetch|> https://wx.test/oslo <|fetch_end|>                                   forced: the call again
<|h_tls|> wx.test:443 <|h_req|> GET /oslo HTTP/1.1 ...                         fetch v3 / v2 as before
```

A failure ends with a reason and v1's `<|fetch_fail|>` (fetch v2 / v3 are silent after it, the model reads it as a
failed fetch): `<|d_nx|>` NXDOMAIN; `<|d_priv|>` a non-public address; `<|d_bad|>` a malformed, mismatched or
truncated answer, a bad pointer, too many records or CNAMEs; `<|d_none|>` no address (NODATA for A and AAAA,
SERVFAIL / REFUSED, no answer from the resolver); `<|d_tc|>` the TC bit: over UDP the net then asks again over TCP
(`<|d_t4|>` / `<|d_t6|>`, below), over TCP it fails. With no address for A
(NODATA, or only other names' records) the net asks for AAAA: `<|d_q6|> ... <|d_send|>`, parsed the same way, then
`<|d_ip6|>` and 16 bytes.

## Tokens: a full byte block

**256 byte tokens `<|x_00|>` .. `<|x_ff|>`**, one per value, then 13 markers (`q4 q6 send ip4 ip6 go nx priv bad
none tc t4 t6`) and 68 state tokens (32 record numbers among them): S = 337, all reserved (only forced). The alternative was to reuse fetch v2's 98 TEXT
tokens for the printable bytes and add 158 for the rest; it saves 98 ids but every TEXT token carries meaning in the
v2 / v3 nets (`last_text`, words, the HTML machine), so the DNS bytes would have had to be proved inert in each of
them, and the byte's value would not be a single feature (two tables). A separate block keeps the DNS bytes invisible
to every other net (they have no features there: only their code bits) and the byte value one feature (`XB`).

**Code width.** On the fetch v3 toy (V = 592, 10 bits) the block takes V to 929: still 10 bits, no net changes width.
On a v2 step (V = 511, 9 bits) it takes V to 848: every tool's code widens to 10 bits and the merge exports every net
again at the new width (fetch v3's mechanism; the filesystem's net takes the merged width). Either way
`tfs.merge --check` compares the old tokens' logits bit for bit (measured below).

Why one state token per answer byte (and not byte tokens for the answer): the parse state of byte i + 1 (a label
length? a character? a pointer? which field of which record?) depends on all the bytes before it, which hard
attention cannot fold; put into the token byte i becomes, it is a feature the next position reads directly
([tfs_fetch3.md](tfs_fetch3.md)'s trick). The raw bytes stay on the tape (the copy head's virtual entries, each with
its window r[i − 16] .. r[i]), readable at the byte's own position, and in the runtime's log (SHA-256). One position
per byte, 1-to-1 with the datagram, so byte i is always at position d + 1 + i: a compression pointer's target offset
T is the position d + 1 + T, one abs head away.

## The query

At a `<|fetch_end|>` whose call passes v1's checks and the allowlist (the same circuit as fetch v2's verdict: length,
characters, scheme, origin), and whose `<|fetch|>` is not the net's own copy (the token before it is not
`<|d_go|>`), the net forces `<|d_q4|>`, then by the byte index t = pos − (the marker's position):

| t | byte |
|---|---|
| 0, 1 | ID: the marker's position (high, low) |
| 2, 3 | 01 00: RD |
| 4 .. 11 | QDCOUNT 1, ANCOUNT / NSCOUNT / ARCOUNT 0 |
| 12 .. 12 + HL | QNAME: the host's labels, each its length then its characters |
| 13 + HL .. 17 + HL | 00, QTYPE (00 01 or 00 1c), QCLASS 00 01 |
| 18 + HL | `<|d_send|>` |

The host is the URL's slots from the scheme's end to the first `:` or `/` (HL characters): **the bytes sent are a
function of the URL the allowlist checked**, as fetch v2's request is.

**v2's URL characters.** In a merge with fetch v2 (its block's id is in the DNS config, `fetch2_lo`; tfs/merge.py
sets it), the net reads the call in fetch v2's 73 URL characters (upper case and `#` are v2 TEXT tokens;
[tfs_fetch2.md](tfs_fetch2.md) "URLs") and uses v2's verdict: the fragment from the first `#` is dropped (Le) before
the scheme and origin checks and the host's end, and its copy of the call forces upper-case characters as v2's
tokens. So it takes over exactly the calls fetch v2 / v3 would send; with v1's 46 characters a call with upper case
in its path would be malformed to this net, silent, and fetch v2 would send it through the runtime's DNS instead. The
host needs no case folding: a call is allowed only if its scheme and host equal an allowed origin's character for
character, and origins are lower case (`check_origin`), so the host this net splits into labels is always lower case
(`https://WX.test/` is denied by both nets). A DNS block without `fetch2_lo` (merged before) keeps v1's characters.

The labels are split in the circuit: for
every slot j, the length of the label after it is Σ_k relu(1 − Σ_{m=j+1..k} B_m) (B_m: slot m is a `.` or past the
host); a query byte is that length at a `.` (and before the first label), the slot's character elsewhere. Allowed
origins must name hosts (labels of 1..63 characters, not an IP literal): `tfs.dns.check_allow`, at the merge.

The ID is predictable (a position). Spoofing protection is the runtime's: a random source port and a socket connected
to the one resolver; the net also checks the ID and the question.

## The answer, as the net parses it

The runtime pages the datagram's bytes r[0 .. n − 1] and a terminator (EOF; CUT past 1024 bytes over UDP, 4096 over
TCP; CFAIL: no answer)
into the copy head. Position d + 1 + i's token is byte i's state (tfs/dns.py `Spec`, which the net matches exactly):

- **Header** (`<|d_hdr|>` x11, decided at byte 11): ID = the query's, QR 1 and opcode 0 (byte 2 in 128..135), else
  bad; TC → `<|d_tc|>`; RCODE 3 → `<|d_nx|>`, another non-zero → `<|d_none|>`; QDCOUNT 1, ANCOUNT ≤ 32, else bad;
  then `<|d_hend|>` (whose position carries ANCOUNT for later heads).
- **Question**: every byte equal to the query's at the same offset (one abs head on the sent byte tokens), else bad;
  its name as `<|d_ql|>` / `<|d_qc|>` / `<|d_qz|>` (no pointers), QTYPE / QCLASS `<|d_qt|>` x4.
- **Records**, ANCOUNT of them. The owner name: its first byte `<|d_nl0|>` (a label length 1..63), `<|d_np0|>` (a
  pointer, ≥ 0xC0) or `<|d_nz0|>` (root); then label characters `<|d_nc|>` while pos + 1 ≤ k + v (k, v: the latest
  label length's position and value, a `latest` head), and at each label boundary `<|d_nl|>`, `<|d_np|>` then
  `<|d_nq|>` (the pointer's second byte ends the name), or `<|d_nz|>`. A byte 64..191 at a boundary: bad.
- **Fixed fields**: TYPE's first byte is `<|d_rrK|>` (K = the record's number: the latest one's + 1, state in token
  identity as fetch v3's link numbers), then `<|d_f|>` x8, and RDLENGTH's second byte decides: `<|d_ra|>` (an A record
  of the query's name, class IN, for an A query: RDLENGTH must be 4, else bad), `<|d_r6|>` (AAAA, 16), `<|d_rcK|>` (a
  CNAME of the query's name: the K-th followed, K ≤ 4, RDLENGTH ≥ 1), `<|d_ru|>` (an address record of the query's
  type and class IN whose owner is **not** the chain's name: its address is checked too) or `<|d_rx|>` (anything
  else: skipped).
- **RDATA**: an address's bytes `<|d_a|>` .. and its last byte `<|d_ap|>` (public, the answer's first), `<|d_aq|>`
  (public, not the first), `<|d_au|>` (public, another name's: never chosen) or `<|d_av|>` (not public, whoever's: the
  check on the window's 4 or 16 bytes); a CNAME target as a name
  (`<|d_cl0|>` / `<|d_cp0|>` .. `<|d_cz|>` / `<|d_cq|>`) that must end exactly at the RDATA's last byte; skipped bytes
  `<|d_x|>`.
- After the ANCOUNT-th record (or the question, for ANCOUNT 0): **the decision**. A `<|d_av|>` in this answer →
  `<|d_priv|>`; else a `<|d_ap|>` → `<|d_ip4|>` / `<|d_ip6|>` and its bytes (from the window carried by the latest
  `<|d_ap|>`), `<|d_go|>` and the call copied character by character; else for A → the AAAA query; else `<|d_none|>`.
  A terminator where a byte is read: bad (EOF / CUT), none (CFAIL).

The authority and additional sections are never read (the parse stops after the answer section).

### Names and compression pointers

Which records are "of the query's name": the chain starts at the question's name (offset 12); a matching CNAME moves
it to its target. Names are compared **by their labels, case-insensitively** (ASCII letters folded), however each is
written:

- a name is read as **runs** of bytes in place: from its start to its zero byte or its first pointer, then, after a
  pointer, the run at its target, and so on. Its **map** is the list of runs, (offset, length) segments. At most 4
  pointers are followed per name; each must point **strictly backward** (no loop can form) and land on a label length
  or a pointer the net parsed as part of a name (in the question, an owner, a CNAME target); a run's end is found by
  its start (the latest name start at or before the target). Anything else (forward, out of range, into the header,
  into a label's characters, into skipped RDATA, a fifth pointer) is a malformed answer: bad.
- an owner matches the chain's name iff its first run's bytes equal the chain name's bytes at the same indices (folded,
  one abs head per index through the chain name's map), and then either the run ends in the zero byte (the whole
  name compared in place) or its first pointer's target is the offset of the chain name's byte at the same index.
- the chain's name is the latest CNAME target's map (carried by its end token `<|d_cz|>` / `<|d_cq|>`), or the
  question's.

This is **sound** (a match is the same name, never a different one) and **complete** for names written in full, for
names compressed to their first occurrence (as servers do), and for names compressed against the chain name's own
bytes. It is fail-closed for the rest: an owner that writes some labels in full and then points into *another* copy
of the name (e.g. `e` + a pointer to the question's `cdn.test`, while the chain's name is the CNAME target written as
`e` `cdn` + a pointer to `test`) compares unequal. Such a record is then "another name's" (`<|d_ru|>`): its address is
still checked public, but not chosen (below, "Oracles": once, the net chose a later record of the same name).

PR #257's net compared names by canonical offset (a pure pointer's target, else its own offset), so every name
written uncompressed, or partly compressed, failed to match; that was the main class of disagreement with a resolver
that decompresses (below: 81% → 96% agreement with the reference on the old fuzz's answers).

## The address check, in the weights

At an address's last byte the net compares the window's bytes with prefix tables (each prefix: equal leading bytes and
a range on the partial byte; tfs/dns.py `V4_REFUSE`, `V6_ALLOW`, `V6_REFUSE`):

| IPv4 refused | |
|---|---|
| 0.0.0.0/8, 10/8, 127/8 | unspecified / "this network", private, loopback |
| 100.64/10 | shared (CGN) |
| 169.254/16 | link-local (the cloud metadata address 169.254.169.254) |
| 172.16/12, 192.168/16 | private |
| 192.0.0/24, 192.0.2/24, 198.18/15, 198.51.100/24, 203.0.113/24 | IETF protocol assignments, documentation, benchmarking |
| 224/3 | multicast 224/4, reserved 240/4, broadcast |

IPv6: public only in 2000::/3 (global unicast), minus 2001::/23, 2001:db8::/32, 2002::/16, 3fff::/20: so ::1, ::,
IPv4-mapped ::ffff:0:0/96, fc00::/7, fe80::/10, ff00::/8, 64:ff9b::/96 and every other reserved block are refused.

**Against fetch v1's runtime** (Python's `ipaddress`: `is_global and not is_multicast`): the IPv4 table is exactly its
ranges on CPython 3.11 (3.12+ marks 192.0.0.9 and 192.0.0.10 global: the net still refuses them); the IPv6 table is
stricter (Python calls e.g. 64:ff9b::/96, ::ffff:8.8.8.8 and much of the reserved space global). Every address the
net calls public is global for Python (`tests/test_tfs_dns.py`, 20,000 random addresses of each family and every
table edge): the net is never more permissive than v1.

**The guarantee.** With the dns tool on, a fetch connects only to an address that the net forced as `<|d_ip4|>` /
`<|d_ip6|>` bytes, and the net forces only addresses that passed the tables above, from an A / AAAA record of the
query's name (after its CNAMEs) in an answer whose ID and question are the query's, and only if **no address record
of the query's type in the answer** failed them, whoever's name it is (a private address mixed with public ones
refuses the answer, v1's "every address public"; an address of a record the net did not match as the name's,
`<|d_ru|>`, is checked as well, so a private A the net cannot attribute ends in `<|d_priv|>`, not in the AAAA query).
This is stricter than a resolver (a private address of an unrelated name refuses the answer: fail-closed). It is a
property of the net equal to the spec at every fuzzed position, not a theorem in the weights (the silence theorems
are).

## The hand-over

Priority 4.4: before fetch v3 (4.5), v2 (5) and v1 (6), so at an allowed call's `<|fetch_end|>` the arbiter keeps the
DNS net's `<|d_q4|>`. During the DNS block the others are silent (their latest marker is `<|fetch_end|>` and DNS tokens
have no features in them). At the end the net forces `<|d_go|>` and the call again: at that `<|fetch_end|>` the DNS
net is silent (its own copy) and fetch v3 / v2 build the request as before. Nothing in fetch v1 .. v3 changed; their
nets are byte-identical builds. A follow (fetch v3's forced call) resolves the same way.

**Redirects.** With fetch v2 merged (`fetch2_lo`), a redirect is resolved in the net as well. Fetch v2 answers a 3xx
whose Location it allowed with `<|h_redirN|>`, the scheme marker (`<|h_tls|>` / `<|h_tcp|>`), the connect line
`HOST:PORT` and `<|h_req|>`. At that `<|h_req|>` (not the DNS net's own copy) the DNS net takes the connect line as its
source: if it is exactly an allowed origin's connect line with the marker's scheme, it forces `<|d_q4|>` and the query
for HOST, parses the answer as above, and at `<|d_go|>` copies the scheme marker, the line and `<|h_req|>`, after which
fetch v2 / v3 build the request as before. The runtime connects that request to the address forced for that host (the
latest chosen address and the host it was resolved for, handed to `DnsPipe`; a host that differs is refused). A
redirect to the same host resolves again (one more query); one off the allowlist, or with a wrong port or scheme, is
fetch v2's to refuse and the DNS net stays silent.

## The runtime

`tfs/dns_rt.py`:

- `DnsUdp((resolver, port), allow=, timeout=3, log=)`, a capability (`io_ops.Capability`, op `dns.udp`): checks the
  query again (one standard question, A or AAAA, IN, for a host on the allowlist: the net builds only those), sends it
  from a random port on a socket connected to the resolver, reads one datagram or times out. It refuses under
  `io_ops.training()` / `TFS_IO_TRAINING=1` (`IOGuardError`): no training forward reaches the network (the tern
  trainer never runs tool nets anyway). Every exchange is a JSON line: resolver, host, qtype, the query's and the
  answer's size and SHA-256, the terminator and a real **status** (`ok`, `cut`, `refused`, `timeout`, `error`; through
  `io_ops.IO` a non-answer is an entry with that status (`io_ops.Failed`: `refused`, `timeout` or `error`, the
  reason in `why`), not an `ok` with an error inside).
- `DnsTcp(resolver, ...)` (op `dns.tcp`, `DnsTcp.like(udp)`): the retry of a truncated answer (RFC 1035 4.2.2,
  RFC 7766): the same checks and training guard as `DnsUdp`, the query with its 2-byte length to the same resolver,
  one connection per query, the message after the answer's 2-byte length paged (at most 4096 bytes, the rest CUT:
  the net answers `<|d_bad|>`); statuses `ok`, `cut`, `short` (closed before the whole message: its bytes paged, the
  net finds it truncated), `refused`, `timeout`, `error`; one JSON line per exchange in the same log
  (`"transport": "tcp"`).
- `DnsPipe(allow, ...)`: fetch v2's pipe (allowlist again, caps, cache, log) whose `_connect` uses the chosen address
  for the block's host and never resolves; the address is checked public again with `ipaddress` (defense in depth);
  through an HTTPS proxy the tunnel is `CONNECT ADDRESS:PORT` (the proxy does not resolve either); TLS checks the
  certificate for the host name. Tests only: `loopback={address: port}` maps a chosen address to a local server.
- `Pager`: after a step whose surviving forced token is the DNS net's `<|d_send|>`, it reads the query block from the
  context, exchanges it (over TCP when the block's marker is `<|d_t4|>` / `<|d_t6|>`) and pages the answer into the
  DNS net's copy head; then, at fetch's `<|h_send|>`, it hands the
  latest chosen address and its query's host to the pipe and runs fetch v3's (v2's) pager.
- `enable(model, allow, udp, pipe, dns=True)`; `dns=False` rebuilds the DNS net with no origins: inert, runtime DNS.
  The chat (`fetch_rt.for_chat`) turns DNS in the net on only with `TFS_DNS_RESOLVER=HOST[:PORT]` (or `system`: the
  first nameserver of /etc/resolv.conf), never with the tests' mappings.

**What is in the weights / outside.** In the weights: the decision to resolve (the allowlist), every byte of the
query, the whole parse of the answer (header, question echo, records, pointers, CNAMEs), the choice of the address and
its public check, the hand-over to fetch. Outside: the UDP socket (send exactly the net's bytes, receive one datagram),
the choice of resolver, the random source port, the connect to the forced address, TLS, the caps and the logs, and the
defense-in-depth re-checks (the query's host on the allowlist, the address public).

## DNS over TCP

An answer with TC set over UDP ends in `<|d_tc|>`, and the net forces the same query again with a new ID (the marker's
position) after `<|d_t4|>` (`<|d_t6|>` for AAAA) and `<|d_send|>`; the runtime sends it over TCP (`DnsTcp`) to the same
resolver and pages the message without its length prefix. The parser is the same; the bounds grew for it: up to 32
answer records (RMAX, was 16) and 4096 answer bytes over TCP (1024 over UDP), one position per byte. A TCP answer
with TC set again, or cut at 4096 bytes, fails (`<|d_tc|>` / `<|d_bad|>` then `<|fetch_fail|>`). Truncation is rare
for A / AAAA queries of single names; the retry costs one more query block and the answer's bytes in context.

## Measured

All on a shared x86-64 Linux container, 1 thread per process, `nice -n 10`. The follow-ups (names by labels, every
address checked, TCP, redirects) first, runs under build/tfs_dns2/; then PR #257's first measurements (canonical
offsets, no TCP, no redirects), runs under build/tfs_dns/, kept for comparison.

### The follow-ups

**The net** (S = 337): on the toy (V = 929, one origin) 16,096 wires, 13,711 ReGLU operations, 94 attention heads, 133
levels; with fetch v2's characters and three origins 16,554 / 14,169 / 94 / 133; merged into fetch v3's tuned toy
16,268 / 13,883 / 94 / 133 (was 13,428 / 11,667 / 87 / 77: the name maps and the redirect source cost 56 levels).
Built in ~25 s by the interpreter.

**Hand-made answers** (`dns_fuzz --cases`, 51 on the final net, v2's characters, three origins): the 34 above, plus
TC then over TCP, TC again over TCP (refused), 32 records over TCP, a private address over TCP, no TCP answer, a TCP
answer cut, TC for AAAA then AAAA over TCP; owners written in full, in upper case, a label then a pointer into the
question, a CNAME target in full with the owner a pointer to it (and the converse), a whole chain in full in mixed
case, a private A in full beside a public one compressed (priv), a private A of another name (priv), an owner pointing
at a later copy of the name (not matched: none), labels then a pointer back into the same name (bad), four pointers
in a row (ip), five (bad); 33 records bad, 32 chosen. **51 / 51**: the expected outcome, the net exactly the spec at
every position, every read used exact.

**Random and adversarial sessions** (`dns_fuzz.run`, the generator now also writing names in mixed encodings (in full,
compressed, partly compressed) and case, TC answers and their TCP answers, and, with fetch v2 merged, redirect chains
of 1..3 to other allowed hosts, the same host, hosts off the allowlist, wrong ports and schemes): three runs, 60
sessions x 3 calls (toy), 40 x 4 (three origins), 40 x 4 (v2's characters, with redirects, on the final net):
**85,719 positions, 67,503 forced, 528 exchanges (25 over TCP): every forced token the spec's, every other position
exactly silent, every read used exact** (the first two runs on the net before the redirect commit, whose parse it did
not change).

**Live, against a stub DNS server on 127.0.0.1 over UDP and TCP** (`dns_fuzz --live`, final net, redirects on): 12
sessions, 24,336 positions, 23,532 forced, 0 wrong, 0 inexact reads, 38 UDP and 15 TCP exchanges (statuses: udp ok
38, tcp ok 12, tcp cut 3), the queries the server received byte-identical to the net's in 12 / 12 sessions.

**Oracles, before / after.** The same 400 answers of each generator under the old spec (canonical offsets) and the
new one (names by labels; a TC answer's "after" includes its TCP retry), each against `ref_resolve` (real
decompression) and dnspython 2.9.2 (build/tfs_dns2/oracle_cmp.json):

| answers | reference agrees, before → after | dnspython agrees, before → after |
|---|---|---|
| PR #257's generator (400) | 325 (81%) → 383 (96%) | 291 (73%) → 345 (86%) |
| the new generator: mixed encodings, case, TC (400) | 258 (65%) → 374 (94%) | 248 (62%) → 353 (88%) |

The remaining differences with the reference (17 + 26): the net refuses as malformed a pointer the reference follows
(into skipped RDATA, a run whose end it cannot find; 15 + 18 "bad / next"), and the net refuses an answer whose only
private address is in a record it does not attribute to the name (4 + 4 "priv / ip" or "priv / next": the address
check on every record, stricter than a resolver), and one owner encoding it does not match (1, "next / ip"). **The
three fuzzed cases of PR #257 where a private A record was skipped as another name's and the AAAA query followed
("next / priv") are gone: 0 after**, in both generators (21 such answers in the new one before). In the fuzz runs,
once (fuzz_v2_s12) the net chose a different address than the oracles: a CNAME target written `e` `cdn` + a pointer
to `test`, then two A records of `e.cdn.test`, the first written `e` + a pointer to the question's `cdn.test` (not
matched: checked public, not chosen), the second partly in full (matched): the net chose the second, the oracles the
first. Both are public addresses of the name, so the guarantee holds; the choice is not "the first" there (Limits).

**The merge.** fetch v3's tuned toy merged with dns (V 592 → 929, 10 bits): `--check 3`, the old tokens' logits equal
bit for bit.

**The toy fetch model** (`tfs.dns_eval` on that merge, 4 held-out sessions per mode, greedy; build/tfs_dns2/eval_*.json):

| | `--mode tcp` (every UDP answer truncated) | `--mode redirect` (/go/ → cdn.test) |
|---|---|---|
| forced tokens = the composite spec's | 100% (5,848, of them 1,356 DNS tokens) | 100% (4,258, 666 DNS) |
| positions where no tool fires: base logits | 100% (97) | 100% (94) |
| DNS queries = the net's bytes | 4 / 4 sessions (24 queries, 12 of them over TCP) | 4 / 4 sessions (9 queries) |
| requests at the site = the spec's | 4 / 4 sessions (12) | 4 / 4 sessions (9) |
| call right / follows / answer / whole reply | 4 / 4, 0 / 4, 0 / 4, 0 / 4 | 4 / 4, 2 / 4, 1 / 4, 1 / 4 |

Every resolution in tcp mode went UDP (TC) → TCP and was exact. In redirect mode the toy never took a /go/ link (0
requests to cdn.test), so **the cross-host redirect was not exercised through the model**; it is covered by the fuzz
(redirect chains, net = spec), the live stub run and `tests/test_tfs_dns.py::test_redirect_to_another_host` (not run
here). The model's replies are the toy's (fetch v3's documented link-picking miss), not the DNS net's.

**Real DNS** (`measure_live.py --dns`): not run in this container (a proxy, and a sandbox that answers DNS with
NXDOMAIN). Run since on the Mac with `measure_live3.py --dns`: "Real network" below.

### PR #257's net

**The net.** For the toy (V = 909, one origin): 13,428 wires, 11,667 ReGLU operations, 87 attention heads, 77 levels
(three origins, one with a port and a hyphen: 13,616 / 11,855 / 87 / 77); built in ~27 s by the interpreter. Fetch v1 ..
v3's nets are unchanged.

**Hand-made answers** (`dns_fuzz --cases`, 34): one A, two (the first chosen), private, public + private (refused),
127.0.0.1, 169.254.169.254, 0.0.0.0, multicast, CNAME → A, two CNAMEs, a CNAME to a suffix of the name (a pure
pointer), a CNAME loop (bad at the 5th), an A for another name only, NODATA then AAAA, NODATA both, NXDOMAIN, SERVFAIL,
TC, a wrong ID, QR 0, a mismatched question, pointers to itself / forward / into the header / into a label / out of
range, a truncated packet, A with RDLENGTH 5, 17 records (bad), 16 records (the last an A: chosen), MX and TXT before
the A, a class-CH A beside an IN one, an uncompressed owner (fail-closed: none), no answer. **34 / 34**: the expected
outcome, the net exactly the spec at every position, every read used exact.

**Random and adversarial sessions** (`dns_fuzz.run`; calls allowed, denied, malformed; answers: good, CNAME chains of
1..5 with loops and stray records, NXDOMAIN / SERVFAIL / REFUSED / NODATA, TC, QR 0, opcode, wrong IDs, QDCOUNT 2,
17 records, mismatched questions, pointer loops / forward / out of range / into the header / into labels / pure-pointer
chains of 1..6, truncated and cut packets, RDLENGTH wrong, no answer, random bytes, uncompressed answers; addresses
drawn from public and from every refused range, v4 and v6). Three runs (30 sessions x 3 calls; 60 x 4; 40 x 4 on the
three-origin net): **54,499 positions, 42,511 forced, 434 exchanges: every forced token the spec's, every other
position exactly silent, every read used exact.**

**Oracles** (the spec's outcome per answer against `ref_resolve`, a resolver with real decompression, and dnspython
2.9.2; the last two runs, 349 answers: 96 addresses chosen, 63 AAAA fallbacks, 117 bad, 36 none, 28 priv, 7 nx, 2 tc):
the reference agrees on 282 (81%), dnspython on 256 (73%). The differences:

| net | reference | dnspython | n | why |
|---|---|---|---|---|
| none / AAAA next | ip | ip (or bad) | 50 | fail-closed names: the same name written uncompressed or partly compressed is not matched |
| AAAA next | priv | priv | 3 | the same: the private record is not the name's for the net, which asks for AAAA instead (never that address) |
| bad | next / none | ip / next / bad | 14 | pointers the net refuses: into the header, into skipped RDATA, chains longer than 4 |
| = reference | = net | other | 28 | dnspython: stricter RDATA parsing in records the net skips, and its RRset grouping (records of one name and type merged) in shuffled CNAME chains |

Never once did the net choose an address an oracle did not choose, or a different one: wherever all three chose an
address it was the same, and wherever the net forced `<|d_ip4|>` / `<|d_ip6|>` the reference agreed.

**Live, against a stub DNS server on 127.0.0.1** (`dns_fuzz --live`: the net's incremental decoder, `DnsUdp`, the
paging; the stub answering with the fuzz's random and adversarial answers, or nothing): 6 sessions, 2,473 positions,
2,071 forced, 24 exchanges: every decoder token the spec's, every read used exact, the queries the server received
byte-identical to the net's.

**Real DNS**: not possible here. The container's resolver (8.8.8.8 in /etc/resolv.conf, and 1.1.1.1) answers every
UDP query, but with NXDOMAIN for every name (example.org, en.wikipedia.org): the sandbox intercepts DNS. Through the
net's decoder with `DnsUdp` on that resolver, the real 29-byte answer for example.org parsed to `<|d_nx|>
<|fetch_fail|>`, the net equal to the spec. No address from the real internet was resolved or connected to.

**The merge.** On fetch v3's tuned toy (`build/tfs_fetch3/tuned/step_00400`, V 592 → 909, 10 bits) and on v2's
(`build/tfs_fetch2/tuned/step_00220`, V 511 → 828: 9 → 10 bits, every net exported again): `--check 3`, the old
tokens' logits equal bit for bit.

**The toy fetch model** (`tfs.dns_eval`, fetch v3's tuned toy merged with dns; 12 held-out sessions of fetch v3's
weather site, 10 weather questions, greedy, the same sessions in each mode; the site and the stub on 127.0.0.1):

| | runtime DNS (the DNS net inert) | DNS in the net |
|---|---|---|
| call right (the start point) | 10 / 10 | 10 / 10 |
| follows right / answer right | 0 / 10, 0 / 10 | 1 / 10, 1 / 10 |
| whole reply right (DNS blocks taken out) | 2 / 12 | 3 / 12 |
| forced tokens = the composite spec's (the DNS net's Spec among the tools') | 100% (10,130) | 100% (9,935, of them 1,776 DNS tokens) |
| positions where no tool fires: base logits (reserved B nb below) | 100% (272) | 100% (267) |
| DNS queries at the stub = the net's bytes | (none sent) | 12 / 12 sessions (24 queries) |
| requests at the site = the spec's, connected to the chosen address | 12 / 12 sessions (30) | 12 / 12 sessions (25), to 93.184.216.34 (the tests' mapping) |
| ms per step (the merged decoder, seven nets, one core) | 105 | 105 |

The toy cannot pick links (fetch v3's documented miss: it follows link 1 or 7 whatever the question); with DNS in the
net it writes the same calls and its follows are no worse, although every fetch now has ~100 more positions it was
never trained on before the page. The DNS blocks themselves are all forced, so they cost the model nothing but
context. One request in DNS mode was a redirect's (the site's /go/ links), connected to the address resolved for the
same host.

**The private-address refusal, in the weights** (`--mode private`: the stub answers wx.test with 10.0.0.5, and the
tests' mapping sends 10.0.0.5 to the site, so nothing but the net stands between the model and the site): 4 / 4
weather sessions, the net forces `... <|d_ra|> <|d_a|> <|d_a|> <|d_a|> <|d_av|> <|d_priv|> <|fetch_fail|>`, every
forced token the spec's (280), **0 requests reached the site**. The same in `tests/test_tfs_dns.py` with a public and
a private address in one answer (the mix refused).

## Real network

`scripts/research_tfs_io/measure_live3.py --dns` (the user's Mac, 2026-11-05, beside the fetch v3 run of
[tfs_fetch3.md](tfs_fetch3.md) "Real network"): the DNS net for the same 8 origins with fetch v2's URL characters
(V = 929, S = 337: 17,069 wires, 14,684 ReGLU operations, 94 heads, 133 levels), its decoder on a call for each of the 7
hosts. **The resolver**: the system's, the first nameserver of /etc/resolv.conf, **209.18.47.62:53**, the ISP's
recursive resolver (a public address: every query to it is an outbound request, counted). For each host:

- **udp**: the net's A query over UDP, the real answer parsed;
- **tcp**: the UDP answer replaced by a truncated one (TC, no records; synthesized, no packet), so the net's retry
  `<|d_t4|>` goes to the same resolver **over TCP**, live;
- **aaaa** (example.com, github.com): the A answer replaced by NODATA (synthesized), so the net's AAAA query goes out
  live over UDP.

Every exchange went through `IO(DnsUdp, DnsTcp)` and its log, and was replayed. Each answer was also read by
`ref_resolve` (tfs/dns.py's reference, real decompression) and dissected independently (records, CNAMEs, TTLs, flags),
and the host resolved by `socket.getaddrinfo` (dnspython is not installed on the Mac: not compared).

| host | answer (udp) | net chose (udp / tcp) | getaddrinfo | positions udp / tcp |
|---|---|---|---|---|
| example.com | 61 B: 2 A (TTL 76) | 104.20.23.154 / 172.66.147.243 | 104.20.23.154, 172.66.147.243 | 144 / 187 |
| www.iana.org | 107 B: **CNAME** www.iana.org.cdn.cloudflare.net (TTL 2,452), 2 A of the target | 104.18.25.232 / 104.18.24.232 | 104.18.24.232, 104.18.25.232 | 193 / 237 |
| en.wikipedia.org | 79 B: **CNAME** dyna.wikimedia.org (TTL 45,625), 1 A (TTL 17) | 208.80.154.224 / same | 208.80.154.224 | 177 / 225 |
| news.ycombinator.com | 54 B: 1 A (TTL 1) | 209.216.230.207 / same | 209.216.230.207 | 164 / 216 |
| www.gnu.org | 45 B: 1 A (TTL 297) | 209.51.188.116 / same | 209.51.188.116 | 128 / 171 |
| github.com | 44 B: 1 A (TTL 60) | 140.82.112.4 / 140.82.114.4 | 140.82.113.3 | 124 / 166 |
| httpbin.org | 77 B: 3 A (TTL 39) | 54.172.45.38 / same | 3.221.253.123, 44.209.237.184, 54.172.45.38 | 160 / 203 |

AAAA, live: example.com 85 B, 2 AAAA (TTL 10): the net chose 2606:4700:10::ac42:93f3 (`<|d_ip6|>`); github.com has
none: NODATA with an SOA in the authority section (112 B), the net `<|d_none|>` `<|fetch_fail|>`.

- **The net equals the spec** at every position of all 16 resolutions (2,876 positions), and its outcome equals
  `ref_resolve`'s on every one of the 16 real answers: the first address of the query's name after its CNAMEs (the
  resolver rotates the order between queries: hence udp and tcp chose different addresses of example.com, iana.org and
  github.com).
- **Against the system resolver**: the chosen address was among getaddrinfo's on every host but github.com, whose
  three lookups (net udp, net tcp, getaddrinfo) gave three different addresses of GitHub's 140.82.112.0/20, one at a
  time, TTL 60: GeoDNS / round robin, not an error.
- **CNAME chains** (iana.org through Cloudflare, Wikipedia through dyna.wikimedia.org) were followed by labels, as
  servers compress them (on iana.org the target is written in full in the CNAME's RDATA and the A records' owners are pointers to it). **Multiple A records**:
  the first chosen, every one checked public. **Truncation**: no real answer had TC set (all ≤ 112 bytes, no EDNS);
  the TCP path ran on the synthesized TC, and the resolver answered all 7 TCP queries (statuses `ok`, the same
  message length as over UDP). No TTL is read by the net (it resolves per call; nothing is cached).
- **Replay**: 16 / 16 identical token for token from their IO logs, 0 packets, 0 lookups; `IO.verify` passed on every
  log.
- **Private addresses, refused in the weights**: each host's real UDP answer, edited (no packet), with its last A
  record set to 10.0.0.5, its first to 127.0.0.1, or its last to 169.254.169.254: 21 / 21 `<|d_priv|>
  <|fetch_fail|>`, the net equal to the spec, 0 packets (on example.com, www.iana.org and httpbin.org a public
  address of the same answer beside the private one: the mix refused).
- **A name off the allowlist gets no query**: the call `https://notallowed.invalid/x` leaves the DNS net silent (0
  forced tokens, no query block), and a query for it built by hand is refused by `DnsUdp` before any socket
  (`refused: not on the allowlist: notallowed.invalid`), 0 packets. Under `io_ops.training()` both `DnsUdp` and
  `DnsTcp` raise `IOGuardError`, 0 packets.
- **ms per step**: 7.0 .. 8.4 (the DNS net alone; ~150-position resolutions).

23 outbound requests: 16 to the resolver (7 UDP A, 7 TCP A, 2 UDP AAAA) and 7 `getaddrinfo` lookups. Not run: the
cross-host redirect through a merged decoder (`measure_live.py --dns --dns-step`: no merged fetch v3 + dns step is in
build/ on this machine), so no fetch connected to an address chosen by the net on the real internet here; IPv6
connections.

## Limits

- Names compared by labels (above): sound, complete for names in full and for the usual compressions, fail-closed for
  an owner that writes labels and then points into another copy of the name (not matched: its address is checked but
  not chosen; a later matching record's may be, so "the first A record" can be a later one in such answers). A
  pointer into RDATA the net skipped (another name's CNAME target, an MX exchange) is refused as malformed.
- Every address record of the query's type is checked, whatever its owner: a private address of an unrelated name in
  the answer refuses it (stricter than a resolver).
- At most 32 answer records, 4 CNAMEs, 4 pointer hops per name; 1024 answer bytes over UDP, 4096 over TCP; no EDNS.
- No DNSSEC; one resolver; the ID is a position (spoofing resistance is the source port's and the resolver's).
- Redirects are resolved in the net only with fetch v2 merged (`fetch2_lo`); a DNS block merged before keeps v1's
  characters and no redirect source.
- IP-literal origins cannot be merged with the dns tool (there is nothing to resolve; the check of a literal address
  would need its own circuit).
- Context: a resolution is ~100 positions (26 query bytes, ~45 answer bytes for one A record, the address, the copied
  call); a CNAME chain or AAAA fallback roughly doubles it.
- Not verified here: `tests/test_tfs_dns.py` (the new tests among them: names by labels, the TCP retry, the redirect,
  `DnsTcp`) was not run through pytest (testing is deferred to the user's Mac); the net was built by the interpreter
  only (not compiled with ternc); no TLS to a real site through `DnsPipe` (the real answers, UDP and TCP, were
  parsed and replayed: "Real network"; the cross-host redirect through a merged decoder was not run); IPv6 connections
  (the chosen v6 addresses were only forced, never connected to).
