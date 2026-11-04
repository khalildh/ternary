# DNS in the net

[Fetch v1](tfs_fetch.md) .. [v3](tfs_fetch3.md) leave name resolution to the runtime: `getaddrinfo`, then "every
address public" (tfs/fetch_rt.py `public_address`), then the connection. The `dns` tool moves DNS into a compiled net:
at an allowed call the net builds the DNS query from the URL it checked, parses the answer the runtime pages back,
**chooses the address and checks that it is public in its weights**, and the runtime connects fetch's request to
exactly that address. What stays outside is the UDP exchange: one datagram out to one configured resolver, one back,
a logged capability that refuses under the training guard.

It is an option. A model gets the tool only with `tfs.merge --tools dns`, and it resolves in the net only when a
resolver is configured; otherwise its net is rebuilt with no origins (it never fires) and the fetch runtime resolves
as before. **Runtime DNS stays the default.**

| part | file |
|---|---|
| the net: verdict, query, answer parse, names, address choice and check, the copy of the call; silence theorems | `examples/wire/dns_net.tern` |
| the spec (the net's meaning, position by position), an independent reference resolver, the query encoder, the address tables, the layout, the embedding and tape, the tool's entry | `tfs/dns.py` |
| the runtime: `DnsUdp` (the capability), `DnsPipe` (fetch v2's pipe to the chosen address), `Pager`, `enable`, `for_chat` | `tfs/dns_rt.py` |
| the fuzz (net vs spec; the spec vs the reference and dnspython), hand-made cases, a stub DNS server, the live check | `tfs/dns_fuzz.py` |
| the toy fetch model with vs without DNS in the net, and the private-address refusal | `tfs/dns_eval.py` |
| the merge (`--tools dns`), the kind, the chat hand-over | `tfs/merge.py` `dns_config`, `tfs/tools.py`, `tfs/fetch_rt.py` `for_chat` |
| tests | `tests/test_tfs_dns.py` |

```sh
uv run python -m tfs.merge RUN3/step_N RUN4/step_N --tools dns --check 3      # on a fetch v3 (or v2) step
uv run python -m tfs.dns_fuzz NET_DIR --cases                                 # the hand-made answers
uv run python -m tfs.dns_fuzz NET_DIR --sessions 60 --calls 4 --seed 2        # random and adversarial answers
uv run python -m tfs.dns_fuzz NET_DIR --live --sessions 10                    # decoder + DnsUdp + a stub on 127.0.0.1
uv run python -m tfs.dns_eval RUN4/step_N --mode dns|runtime|private --n 12   # the toy model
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
SERVFAIL / REFUSED, no answer from the resolver); `<|d_tc|>` the TC bit (TCP fallback, below). With no address for A
(NODATA, or only other names' records) the net asks for AAAA: `<|d_q6|> ... <|d_send|>`, parsed the same way, then
`<|d_ip6|>` and 16 bytes.

## Tokens: a full byte block

**256 byte tokens `<|x_00|>` .. `<|x_ff|>`**, one per value, then 11 markers (`q4 q6 send ip4 ip6 go nx priv bad
none tc`) and 50 state tokens: S = 317, all reserved (only forced). The alternative was to reuse fetch v2's 98 TEXT
tokens for the printable bytes and add 158 for the rest; it saves 98 ids but every TEXT token carries meaning in the
v2 / v3 nets (`last_text`, words, the HTML machine), so the DNS bytes would have had to be proved inert in each of
them, and the byte's value would not be a single feature (two tables). A separate block keeps the DNS bytes invisible
to every other net (they have no features there: only their code bits) and the byte value one feature (`XB`).

**Code width.** On the fetch v3 toy (V = 592, 10 bits) the block takes V to 909: still 10 bits, no net changes width.
On a v2 step (V = 511, 9 bits) it takes V to 828: every tool's code widens to 10 bits and the merge exports every net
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

The runtime pages the datagram's bytes r[0 .. n − 1] and a terminator (EOF; CUT past 1024 bytes; CFAIL: no answer)
into the copy head. Position d + 1 + i's token is byte i's state (tfs/dns.py `Spec`, which the net matches exactly):

- **Header** (`<|d_hdr|>` x11, decided at byte 11): ID = the query's, QR 1 and opcode 0 (byte 2 in 128..135), else
  bad; TC → `<|d_tc|>`; RCODE 3 → `<|d_nx|>`, another non-zero → `<|d_none|>`; QDCOUNT 1, ANCOUNT ≤ 16, else bad;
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
  CNAME of the query's name: the K-th followed, K ≤ 4, RDLENGTH ≥ 1), or `<|d_rx|>` (anything else: skipped).
- **RDATA**: an address's bytes `<|d_a|>` .. and its last byte `<|d_ap|>` (public, the answer's first), `<|d_aq|>`
  (public, not the first) or `<|d_av|>` (not public: the check on the window's 4 or 16 bytes); a CNAME target as a name
  (`<|d_cl0|>` / `<|d_cp0|>` .. `<|d_cz|>` / `<|d_cq|>`) that must end exactly at the RDATA's last byte; skipped bytes
  `<|d_x|>`.
- After the ANCOUNT-th record (or the question, for ANCOUNT 0): **the decision**. A `<|d_av|>` in this answer →
  `<|d_priv|>`; else a `<|d_ap|>` → `<|d_ip4|>` / `<|d_ip6|>` and its bytes (from the window carried by the latest
  `<|d_ap|>`), `<|d_go|>` and the call copied character by character; else for A → the AAAA query; else `<|d_none|>`.
  A terminator where a byte is read: bad (EOF / CUT), none (CFAIL).

The authority and additional sections are never read (the parse stops after the answer section).

### Names and compression pointers

Which records are "of the query's name": the chain starts at the question's name (offset 12); a matching CNAME moves
it to its target. Names are compared by **canonical offset**:

- a name that starts with a label (or is the root) is its own offset;
- a name that is a pure pointer is the canonical offset of its target, followed at most 4 times; each pointer must
  point **strictly backward** (so no loop can form) and land on a position whose token is a label length (a label
  start the net parsed: in the question, an owner, a CNAME target); anything else (forward, out of range, into the
  header, into a label, into skipped RDATA, a chain of more than 4) is a malformed answer: bad.

At RDLENGTH, the owner's canonical offset is computed by four chained abs heads (hop h reads the token at d + 1 + T_h:
is it a label start, a pointer, and the pointer's value, a wire computed at that position from the window); the
chain's current name is the canonical offset carried by the latest CNAME target's end token (`<|d_cz|>` /
`<|d_cq|>`), or 12.

This is **sound**: equal canonical offsets are the same bytes, the same name. It is **complete for compressed
answers**: a compressor that writes every repeated name as a pointer to its first occurrence (as DNS servers do)
gives equal names equal canonical offsets. It is **fail-closed** otherwise: the same name written again in full
(uncompressed answers), or as labels plus a pointer to a name written whole before, compares unequal; those records
are not the query's name's, and the answer typically ends in `<|d_none|>` (or the AAAA query). Measured below as the
main class of disagreement with a resolver that decompresses.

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
query's name (after its CNAMEs) in an answer whose ID and question are the query's, and only if no address of that
name in the answer failed them (a private address mixed with public ones refuses the answer, v1's "every address
public"). This is a property of the net equal to the spec at every fuzzed position, not a theorem in the weights
(the silence theorems are). Records the net does not match (other names, the uncompressed repeats above) are not
checked: an answer with a private A record for the name written uncompressed beside nothing else matched ends in
`<|d_none|>` / the AAAA query, never in that address.

## The hand-over

Priority 4.4: before fetch v3 (4.5), v2 (5) and v1 (6), so at an allowed call's `<|fetch_end|>` the arbiter keeps the
DNS net's `<|d_q4|>`. During the DNS block the others are silent (their latest marker is `<|fetch_end|>` and DNS tokens
have no features in them). At the end the net forces `<|d_go|>` and the call again: at that `<|fetch_end|>` the DNS
net is silent (its own copy) and fetch v3 / v2 build the request as before. Nothing in fetch v1 .. v3 changed; their
nets are byte-identical builds. A follow (fetch v3's forced call) resolves the same way. **Redirects** do not go
through DNS: the request after a redirect is connected to the latest chosen address only if the Location's host is
the name that address was resolved for, else refused (CFAIL; documented limit).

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
- `DnsPipe(allow, ...)`: fetch v2's pipe (allowlist again, caps, cache, log) whose `_connect` uses the chosen address
  for the block's host and never resolves; the address is checked public again with `ipaddress` (defense in depth);
  through an HTTPS proxy the tunnel is `CONNECT ADDRESS:PORT` (the proxy does not resolve either); TLS checks the
  certificate for the host name. Tests only: `loopback={address: port}` maps a chosen address to a local server.
- `Pager`: after a step whose surviving forced token is the DNS net's `<|d_send|>`, it reads the query block from the
  context, exchanges it and pages the answer into the DNS net's copy head; then, at fetch's `<|h_send|>`, it hands the
  latest chosen address and its query's host to the pipe and runs fetch v3's (v2's) pager.
- `enable(model, allow, udp, pipe, dns=True)`; `dns=False` rebuilds the DNS net with no origins: inert, runtime DNS.
  The chat (`fetch_rt.for_chat`) turns DNS in the net on only with `TFS_DNS_RESOLVER=HOST[:PORT]` (or `system`: the
  first nameserver of /etc/resolv.conf), never with the tests' mappings.

**What is in the weights / outside.** In the weights: the decision to resolve (the allowlist), every byte of the
query, the whole parse of the answer (header, question echo, records, pointers, CNAMEs), the choice of the address and
its public check, the hand-over to fetch. Outside: the UDP socket (send exactly the net's bytes, receive one datagram),
the choice of resolver, the random source port, the connect to the forced address, TLS, the caps and the logs, and the
defense-in-depth re-checks (the query's host on the allowlist, the address public).

## DNS over TCP (not built)

An answer with TC set ends in `<|d_tc|>` `<|fetch_fail|>`. A fallback would be small in the runtime (the same query
with a 2-byte length prefix over TCP to the resolver, the answer paged without its prefix) and moderate in the net:
`<|d_tc|>` would become a marker after which the net forces the same query again (`<|d_q4t|>`, a new ID) and `<|d_send|>`
means TCP; the parser is unchanged, but an answer that needed TCP is larger than 512 bytes and usually has more than
16 records, so RMAX (and the context: one position per byte) would have to grow too. Truncation is rare for A / AAAA
queries of single names; not built.

## Measured

All on a shared x86-64 Linux container, 1 thread per process, `nice -n 10`; runs under build/tfs_dns/.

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

## Limits

- Names compared by canonical offset (above): uncompressed repeats of a name are not matched (fail-closed). A pointer
  into RDATA the net skipped (another name's CNAME target, an MX exchange) is refused as malformed.
- At most 16 answer records, 4 CNAMEs, 4 pointer hops; 1024 answer bytes; no EDNS (a server answers in ≤ 512 bytes).
- No TCP fallback; no DNSSEC; one resolver; the ID is a position (spoofing resistance is the source port's and the
  resolver's).
- Redirects to another host are refused in DNS mode (no DNS step for a Location).
- IP-literal origins cannot be merged with the dns tool (there is nothing to resolve; the check of a literal address
  would need its own circuit).
- Context: a resolution is ~100 positions (26 query bytes, ~45 answer bytes for one A record, the address, the copied
  call); a CNAME chain or AAAA fallback roughly doubles it.
- Not verified here: the test file (`tests/test_tfs_dns.py`) was written but the suite was not run (testing is deferred
  to the user's Mac; its functions were exercised by hand through scratch scripts: the light tests and the merged-model
  ones); the net was built by the interpreter only (not compiled with ternc); no real DNS answer with an address (the
  container's resolver answers NXDOMAIN to everything); no TLS to a real site through `DnsPipe` (every connection went
  to a local server through the tests' mapping); IPv6 connections (the chosen v6 addresses were only forced, the
  fallback exercised in the fuzz and the cases, never connected to).
