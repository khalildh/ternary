# Networking protocol computation in compiled weights

`examples/wire/protocol*.tern` begins moving transport and TLS **algorithms**
into exact integer ReGLU circuits. This is work in the private ternary repo.
It does not change or publish the standalone fetch3 release.

The compiled graph contains only constant cells, input/output maps, and
`(sum +/- inputs) * relu(sum +/- inputs)` operations. Every graph coefficient
is -1 or +1. A large arithmetic constant occupies an explicit constant cell;
it is not a nontrit coefficient. The evaluator has no UDP, TCP, SHA, HMAC or
HKDF callback. New connection state and keys are inputs/device tensors;
connection secrets are never baked into exported weights.

## Implemented capability matrix

| Component | In compiled weights | Execution/tests | Missing for a real protocol stack |
|---|---|---|---|
| UDP/IPv4 transmit | Header byte encoding, runtime-length payload gating, IPv4 pseudoheader, odd-byte padding, end-around carry, checksum, computed-zero encoding | Native CPU vs independent one's-complement oracle, caps 0/1/32/1472; Metal exact parity at cap 32 | IP header, routing, packet I/O, ICMP errors, fragmentation, IPv6 pseudoheader |
| UDP/IPv4 receive | Raw eight-byte header decoding, actual/declared length agreement, truncation refusal, checksum verification, separate strict and IPv4-optional checksum verdicts | Native CPU, 96 raw-packet/corruption/truncation fixtures | Same IP/packet bridge work; zero checksum is accepted only in the explicitly labeled IPv4-optional output |
| TCP control subset | Active-open SYN/SYN-ACK transition, 32-bit modular sequence/ACK arithmetic, stop-and-wait sends, peer-window gating, cumulative/partial ACKs, in-order receive, duplicate/out-of-order ACK response, explicit-clock retransmission | 18-step CPU recurrence including sequence wrap, malformed ACKs, partial ACK, timeout and zero-window rejection; nine-step Metal trace with recurrent state on device | Raw TCP header/checksum, payload buffers, general receive windows, reassembly, FIN/RST, options, congestion control, loss recovery and a packet bridge. **This is not an RFC-complete TCP implementation.** |
| HMAC-SHA256 | Key preprocessing (including keys >64 bytes), ipad/opad XOR, SHA padding, block chaining, inner and outer hashes, byte output packing | RFC 4231 cases 1/2/6, empty key/message, random keys/messages using the same immutable graph; native CPU. Metal matches case 1 and a second runtime key/message through the same exported graph | Recurrent size/performance optimization, side-channel review |
| HKDF-SHA256 | Complete extract and expand, previous-block chaining and counters inside one graph; 1..64 output bytes | RFC 5869 cases 1 and3, including empty salt/info and a 42-byte two-block expansion | Full handshake schedule; broader bounds and recurrent implementation |
| TLS key-derivation macros | HKDF-Expand-Label serialization/prefix/lengths and expansion; Derive-Secret includes SHA256 of runtime transcript bytes in the same graph | RFC 8448 derived-secret vector; random keys/contexts/transcripts, empty context, a two-block label expansion; CPU | Full handshake state machine and complete key schedule; GPU measurements of these additional macros |
| ChaCha20 | All quarter rounds, 32-bit modular adds/XOR/rotations, counter advancement, message XOR, counter-exhaustion rejection | RFC 8439 block and random independent OpenSSL reference cases; message lengths0/1/63/64/65/114/256; CPU | TLS record nonces and framing; GPU measurements |
| Poly1305 | Runtime-key clamping, message block encoding, exact radix-2^26 multiply/reduce, canonical modular reduction, final128-bit pad addition | RFC 8439 tag; 180 random/zero/all-ones/carry-edge cases, lengths0..1024; CPU | Broader bounds and GPU measurements |
| ChaCha20-Poly1305 AEAD | One graph joins the ChaCha20 one-time-key/ciphertext circuits and Poly1305; AAD/ciphertext padding and length encoding, tag verification, failed-authentication plaintext suppression | RFC 8439 encrypt/decrypt, 10 public-length profiles vs independent cryptography library, every key/nonce/AAD/ciphertext/tag byte tampered separately, generic exported trit-graph replay; CPU | GPU measurements and side-channel review |
| TLS 1.3 protected-record subset | Traffic-IV XOR padded64-bit sequence nonce, nonwrapping sequence advancement, raw header encoding/validation and AAD, full ChaCha20-Poly1305, inner-content-type and trailing-zero-padding parsing, authenticated content release | Nine profiles with 0..255 content bytes, 256-byte inner plaintext, 64-bit sequence carries/max refusal; independently authenticated invalid headers/types rejected; actual-length/truncation refusal and every raw-record byte tampered; CPU | Handshake/traffic-key lifecycle, streaming variable-length records, alerts/key updates, full record-size range, GPU measurements |
| TLS 1.3 handshake | Not implemented | Not tested | Client/server messages, negotiation, transcript state, ephemeral key exchange, Finished validation |
| Certificates/identity | Not implemented | Not tested | DER/X.509, signature verification, trust path, hostname/SAN, validity time and policy |
| Live web through new stack | Not implemented | Not tested | Integration of all required stages above; existing host TLS remains existing host TLS |

These tests establish exact algorithm execution under the documented input
contracts. They do not establish a trained model choosing networking actions,
a general TLS client, or live Internet transport through the new graphs.

## Interfaces and bounds

`protocol.udp4(CAP)` accepts four IPv4 pseudoheader address words, source and
destination ports, actual payload length, a received-length/checksum candidate,
and CAP payload bytes. CAP is public and fixed at build time (0..1472); length
and every byte vary at runtime. It produces the checksum and validity verdicts,
then the generated eight-byte UDP header and the gated payload. Bytes beyond
actual length become zero in the graph.

`protocol.udp4_receive(CAP)` instead accepts four address words, actual datagram
byte count, and raw `8+CAP` byte slots. Header decoding happens in the circuit.
It rejects actual lengths below eight and length mismatches, and checks exactly
the actual bytes. Unused slots can contain arbitrary bytes. The IP metadata
must come from the packet bridge; this circuit does not parse IPv4 headers.

`protocol.tcp_step()` is one constant-size recurrent transition. Its seven
state fields are phase, SND.UNA, SND.NXT, RCV.NXT, peer window, deadline and
retry count. Events are tick/open/SYN-ACK/ACK/data/send. This is a stop-and-wait
profile: reachable flight is at most 65535 bytes and at most one send is in
flight. Inputs are decoded events, not complete wire packets. State must start
closed and follow valid transitions; arbitrary forged state is outside the
contract. Clock ticks and an RTO in 1..60000 milliseconds are explicit inputs;
clock wrap is excluded by the declared 48-bit range. Payload retention and
retransmission bytes remain a future integration step. No live TCP connection
is exercised by the synthetic event traces.

`protocol_tls.hmac_net(KEY_BYTES, MESSAGE_BYTES)` specializes only public byte
lengths (key 0..256, message 0..1024). `hkdf_net(SALT_BYTES, IKM_BYTES, INFO_BYTES,
OUTPUT_BYTES)` accepts salt 0..256, IKM 0..1024, info 0..256, output 1..64. All key,
message and info bits are runtime inputs. SHA padding depends on public fixed
lengths and is encoded in weights, with SHA block chaining in the same graph.
`tls_label_net(LABEL, CONTEXT_BYTES, OUTPUT_BYTES)` takes a runtime 32-byte
secret and context; `tls_derive_net(LABEL, TRANSCRIPT_BYTES)` additionally hashes
the runtime transcript inside the graph. The public TLS label selects a fixed
profile. RFC 8448's early-secret/empty-transcript fixture derives
`6f2615a108c702c5678f54fc9dbab69716c076189c48250cebeac3576c3611ba`.
The CPU harness merely changes hex/bytes into bit slots and reads packed output
bytes; no crypto arithmetic runs in that harness.

`protocol_tls_record.seal_net(N, PADDING)` accepts a 32-byte traffic key,
12-byte traffic IV, eight big-endian sequence bytes, one inner content-type
byte and N content bytes. It returns validity, the next eight sequence bytes,
and the entire protected record. `open_net(INNER_BYTES)` accepts key/IV/sequence,
an actual received byte count, and raw header/ciphertext/tag slots. It returns
validity, next sequence, content type/length and fixed content slots. Valid
inner types are alert21, handshake22 and application_data23; upper-layer
message semantics are not checked here. Invalid records leave the sequence
unchanged and zero all content/type/length outputs. The maximum sequence
value is refused rather than wrapped; key update/close remains future work.
The 64-bit counter is represented as bytes and advanced by bit circuits, so it
does not overflow Tern's 40-trit scalar integer range.

Current crypto and record graphs specialize **exact public input lengths**;
keys, IVs, counters, message contents and transcript bytes remain runtime
inputs. Different public sizes currently require different compiled profiles.
These are bounded algorithm milestones, not a streaming TLS implementation.
The next integration needs a recurrent byte/block engine so real records and
handshakes of varying length use a single frozen graph. UDP already supports
runtime lengths within its fixed cap.

Example sizes: UDP cap 32 is 380 wires / 249 operations / 27 layers; TCP is 111
wires / 83 operations / 10 layers. HMAC(20,8) is 661398 wires. RFC 5869 case 1's
full extract+42-byte expand is 1980898 wires, built and CPU-evaluated in about
2.7 seconds on this Mac. Those are observed fixture timings, not throughput or
full-model inference claims. Monolithic crypto graphs are milestones; the
existing round-serial SHA and recurrent wire VM offer a route to fixed-size
crypto state machines.

## Running focused checks

```sh
uv run python -m tern.check examples/wire/protocol_net.tern
uv run python -m tern.check examples/wire/protocol_crypto_net.tern
uv run pytest -q -n0 tests/test_wire_protocol.py

uv run python -m tern.compiler examples/wire/protocol_net.tern -o /tmp/protocol_net
/tmp/protocol_net export udp4 32 /tmp/udp.weights
/tmp/protocol_net export udp4rx 32 /tmp/udp_rx.weights
/tmp/protocol_net export tcp 0 /tmp/tcp.weights

uv run python -m tern.compiler examples/wire/protocol_crypto_net.tern -o /tmp/protocol_crypto
TERN_GC_MAX_MB=4096 /tmp/protocol_crypto hmacexport 20 8 /tmp/hmac.weights
```

The portable `.weights` envelope consists of `I` input wires with ranges, `C`
constant cells, `R` ReGLU rows with depth and signed wire indices, and `O`
output wires. Negative term `-1-w` means weight-1 on wire w, nonnegative w
means weight+1. Tests validate topological ordering and replay the export in a
generic evaluator. `tfs.native.write_artifact` is offline serialization glue
for the existing generic int64 Tern/Metal runner, not a protocol runtime.

`protocol_recurrent_gpu.tern` is a generic state-feedback driver: it copies an
output prefix into the next input prefix on device, without interpreting
state fields. Build with `TERN_PATH=examples`. The TCP Metal test supplies
only events; it never supplies the expected next state as an input.

Observed focused verification: 17 tests passed together in 22.61 seconds; the
additional exported HMAC Metal test passed in 28.06 seconds including graph
build/export, offline conversion, native compilation and two GPU evaluations.
HKDF currently has CPU coverage; it has not been run on Metal. No full model
checkpoint is used by these protocol tests.
After adding the TLS key-derivation macros, all 11 focused CPU crypto tests
passed in 21.62 seconds, including the existing HMAC/HKDF regression checks.
Additional CPU checks: ChaCha20 8 tests in 4.01 seconds; Poly1305 11 tests
in 1.49 seconds; complete AEAD 13 tests in 22.51 seconds. Authentication failures
return a zero validity flag and zero every plaintext output slot. Crypto from
the independent Python cryptography library is a test oracle only; the Tern
execution path calls only the generic circuit evaluator.
TLS protected records add 11 CPU tests passing in 16.67 seconds. There are 66
distinct focused tests across the grouped runs, including the three existing
Metal tests; no additional GPU test was run for the newer TLS macros, AEAD or
record layer while the actor/full-model experiment owns the GPU slot.

Focused checks are intentional. The full pre-merge suite is skipped at the
user's request. No new physical socket/packet I/O or real HTTPS is tested.

## Supported-profile plan

Target a deliberately narrow TLS 1.3 client over the existing **raw TCP byte
bridge** first. The bridge can retain kernel TCP initially; that does not make
TCP weights complete. Proposed first profile: TLS_CHACHA20_POLY1305_SHA256,
X25519, a bounded certificate chain and an explicitly implemented certificate
signature algorithm, SNI/hostname validation, and no 0-RTT/resumption initially.
This profile is a plan, not a compatibility claim; a server must negotiate a
supported combination or the circuit must fail closed.

1. Extend the implemented protected-record subset to variable-length streaming,
   full record bounds, key-update/alert state and device context integration.
   Authentication failure must continue to release no plaintext.
2. Add X25519 with RFC 7748 vectors and required invalid-shared-secret checks.
   Feed fresh OS/device entropy as an explicit input; keep ephemeral private
   keys in session memory. No fixed fixture key becomes a live credential.
3. Add a bounded handshake state machine and negotiation/parser rejection
   tests, then Finished checks using the compiled transcript/key schedule.
4. Implement DER/X.509 parsing, the selected certificate signature algorithm,
   trust-path/hostname/validity checks and negative fixtures. Trust roots and
   current time are explicit policy inputs. Do not replace identity validation
   with a hardcoded PSK or pinned successful transcript.
5. Compare complete records/handshakes to an independent reference endpoint,
   mutate every authenticated field, then test real HTTPS through raw TCP with
   all host TLS/crypto disabled. Only then claim that TLS for this supported
   profile runs through weights.
6. Separately extend TCP into packet parsing/checksum, buffer/reassembly,
   windows, close/reset, loss and congestion control, and connect it to a raw
   packet capability. Physical delivery remains a device/OS capability.

AEAD, key exchange, authentication and TCP completion are substantial required
work. Existing fetch3/DNS host transports remain unchanged by these milestones.

References: [UDP RFC 768](https://www.rfc-editor.org/rfc/rfc768.html),
[TCP RFC 9293](https://www.rfc-editor.org/rfc/rfc9293.html),
[HMAC vectors RFC 4231](https://www.rfc-editor.org/rfc/rfc4231.html),
[HKDF RFC 5869](https://www.rfc-editor.org/rfc/rfc5869.html),
[TLS 1.3 RFC 8446](https://www.rfc-editor.org/rfc/rfc8446.html),
[TLS 1.3 trace vectors RFC 8448](https://www.rfc-editor.org/rfc/rfc8448.html),
[ChaCha20/Poly1305 RFC 8439](https://www.rfc-editor.org/rfc/rfc8439.html),
[existing SHA circuit](wire_sha256.md), [recurrent wire VM](wire_vm.md).
