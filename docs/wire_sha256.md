# SHA-256 as an exact wire circuit

SHA-256 (FIPS 180-4) compiled into exact ternary-weight nets ([wire.md](wire.md): every weight −1, 0 or +1, every
operation a ReGLU `(Σ ±1 · left) · relu(Σ ±1 · gate)`), in two forms:

- **(a) one block in one forward pass**: the compression function as one deep circuit, 512 message bits and 256
  chaining bits in, 256 bits out. Messages are padded and chained by the host, one pass per block.
- **(b) round-serial through the context**: a compiled tool, `<|sha|> BYTES <|sha_go|>`, whose net forces the round
  state one byte per position (the message schedule, A and E of each round), then the digest, reading its own earlier
  bytes back by hard attention. Padding and multi-block messages are in the net.

Both are exact on every test: the NIST vectors (a million 'a's in (a)), random messages against hashlib and the tern
program `tern/std/sha256.tern`. Circuit (a) is also proved by `wire_stark` ([wire_stark.md](wire_stark.md)): 17
segment proofs for one block, 286 s on one thread (6.3 MB of proofs).

| file | what |
|---|---|
| `examples/wire/sha256_wire.tern` | the gadgets, the multi-operand add, the block circuit, its segments, two runners (sparse layers, flat), the plain-tern reference, the `.wnet` export, the theorems |
| `examples/wire/sha256_net.tern` | the CLI: `stats`, `vectors`, `fuzz`, `reduced`, `digest`, `seg`, `stark` |
| `examples/wire/sha_tool_net.tern` | the round-serial tool's net (on `toolnet.tern`), its silence theorems, the export |
| `tfs/sha_tool.py` | the tool's spec (the stream read the way the net reads it), token layout, embedding, `generate` / `digest_hex` (the net alone, incrementally) |
| `scripts/research_sha256/stark_segments.py` | prove + verify the 17 segments of one block, check their links from the verified statements |
| `scripts/research_sha256/tool_run.py`, `io_chain.py` | the tool on the NIST vectors and random messages; the I/O log's hash chain computed by it |
| `tests/test_wire_sha256.py` | the tests |

```sh
uv run python -m tern.compiler examples/wire/sha256_net.tern -o build/sha256/sha256_net
build/sha256/sha256_net stats 16                          # sizes (LIMB 16 or 32)
build/sha256/sha256_net vectors 16 million                # NIST vectors, a million 'a's
build/sha256/sha256_net fuzz 16 500 7 build/sha256/f.txt   # random messages vs tern/std/sha256.tern (+ hashlib: the file)
build/sha256/sha256_net seg 16 4 build/sha256/seg4 616263  # one block as 17 .wnet segments, for wire_stark
uv run python -m tern examples/wire/sha_tool_net.tern 70 331 build/sha256/tool   # the tool net (LO V DIR)
uv run python scripts/research_sha256/tool_run.py 1 100 300
uv run pytest -q tests/test_wire_sha256.py
```

## The encoding: bits, and adds without carry chains

Every value is a bit wire (0 or 1); a word is 32 of them. A rotation or shift is a renaming of wires, free. The
nonlinear functions fold into the ReGLUs of their consumer:

| gadget | as relus over bits | |
|---|---|---|
| xor of 3 (Σ0, Σ1, σ0, σ1) | y − 2 relu(y − 1) + 2 relu(y − 2), y = x1 + x2 + x3 | `xor3` |
| xor of 2 (σ's shifted-out bits) | y − 2 relu(y − 1) | `xor2` |
| Maj(a, b, c) | relu(y − 1) − relu(y − 2), y = a + b + c | `maj` |
| Ch(e, f, g) | relu(e + f − 1) + relu(g − e) | `ch` |

The cost of SHA-256 is its 32-bit modular adds of up to 7 operands (T1 + T2 has h, Σ1, Ch, K, W, Σ0, Maj). A carry
chain would be 32 sequential levels per add. Instead, with col_j the column sum of place j and
L_{k+1} = Σ_{j≤k} 2^j col_j, bit k of the sum is

    floor(L_{k+1} / 2^k) mod 2  =  Σ_{m=1..M} (−1)^(m+1) [L_{k+1} ≥ m·2^k],    [x ≥ T] = relu(x − T + 1) − relu(x − T)

with M = floor(max L_{k+1} / 2^k) ≤ 2n − 1, so all 32 bits come out in parallel, in four levels:

1. **pieces**: every gadget piece of every operand at place j, scaled: 2^j · relu(form). The power of two is a
   constant cell on the left side (weight +1), so no coefficient leaves the trits and no balanced-ternary ladder is
   needed. 2^j · Σ_j is three such relus of the same y; a constant addend (K_t) goes into the L's constant;
2. **L_{k+1}**, one wire per place (a sum of pieces);
3. **the steps** [L_{k+1} ≥ m·2^k], two relus each;
4. **the bit**, their alternating sum.

The next round's gadgets read those bits, so one round is 4 levels. Values: L reaches 7 · 2^32 ≈ 3·10^10, fine in the
int64 runners, not for `wire_stark`, whose range checks need wire values below ~2^26 (fan-in · 2^(2B) < p/2). So the
add has a second form, **limb 16**: the low half's bits as above, the carry out c = floor(L_16 / 2^16) = Σ_t
[L_16 ≥ t·2^16] (the same steps that make bit 15), and the high half's steps read H_{k+1} + c, H_{k+1} the high
half's own sum. Every wire stays below 2^19 (max |wire| 425,984); one round is 5 levels.

### Size (the block circuit: 48 schedule adds, 64 × 2 round adds, 8 final adds)

| | limb 32 | limb 16 |
|---|---|---|
| wires | 166,566 | 166,103 |
| ReGLU operations | 164,488 | 164,488 |
| nonzero trits | 1,505,586 | 1,662,454 |
| levels (depth) | 260 | 324 |
| largest wire value | 7 · 2^32 | 425,984 (< 2^19) |

One add, as a gadget (`build/sha256/gadgets.tern`, the scaled pieces included): 2 operands 1,686 trits (limb 16) /
2,007 (limb 32), 4 operands 4,510 / 4,191, 7 operands 10,654 / 7,455; an xor of two words with its bits materialized,
320 trits. The schedule's σ's and the rounds' Σ / Ch / Maj cost nothing of their own: they are pieces of the adds.

Building the circuit takes 0.45 s compiled and 10-13 minutes in the interpreter (1.5M terms, one at a time).

### Theorems (proved when `sha256_wire.tern` loads)

`xor3`, `xor2`, `maj`, `ch` (the gadgets on bits are the functions they implement), `step` ([x ≥ T] for every pair of
integers up to 10^12), `pair` (two consecutive steps at T and T + s are the indicator of [T, T + s)) and `disjoint`
(those intervals for T and T + d, d ≥ s, never overlap). With them, the argument that **every bit wire is 0 or 1** is
an induction over the levels, in the file's comment: the gadgets on bits give each column an integer sum in 0 .. n,
so each L is an integer in 0 .. Xmax (computed exactly by `add`), and a bit wire is a sum of disjoint interval
indicators (`pair`, plus a last unpaired step that is an interval because X ≤ Xmax), hence 0 or 1, and equal to
floor(X / 2^k) mod 2. A theorem stating the whole alternating sum at once (13 steps over a quotient and remainder,
`addbit`) was not decided by the prover in 20 minutes: its comparisons are nonlinear (q · 2^k). Every run also
asserts that every output wire is a bit.

## (a) One block in one forward pass

Two runners in `sha256_wire.tern`, besides wire.tern's `w_ref` (the dense `w_compile` layout would be wires² per
layer):

- `snet` / `s_run`: the circuit as 324 sparse layers, `v[idx] = (Wl @ v) · relu(Wg @ v)` with Wl, Wg gathered by
  `take` and summed by `scatter_add`: about 220 ms per block compiled;
- `fnet` / `f_run`: w_ref on flat int vectors: **10 ms per block** compiled.

| check | result |
|---|---|
| NIST: "", "abc", the 448-bit and the 896-bit messages, both limbs, both runners | 4 / 4 exact (1, 1, 2, 2 blocks) |
| a million 'a's (limb 16, flat runner) | exact (`cdc76e5c…12cd0`), 15,625 forward passes, 157 s |
| random messages (0 .. 200 bytes, a quarter of them 50 .. 70: the one / two block edge) vs tern/std/sha256.tern and hashlib | 500 messages (1,011 blocks) limb 16, 500 (1,054 blocks) limb 32: 0 wrong; every eighth also through the layered runner |
| reduced-round circuits (4, 6, 17 rounds) vs a plain-tern reference, in the interpreter, both runners against w_ref | exact (`reduced`) |
| the interpreter's export (`stark 16 64`: every weight and every wire value of the "abc" run, 16.8 MB) vs the compiled program's (compiler.py, x86-64) | byte-identical (13 min to build in the interpreter) |
| the tool net's export (b), interpreter vs compiled | byte-identical (all 22 files) |

## (b) Round-serial through the context

```text
<|sha|> B_0 .. B_{n-1} <|sha_go|>   ->   rows  <|sha_ans|>  D_0 .. D_31  <|sha_done|>      0 <= n <= 1000
                                    ->   <|sha_err|>                                         malformed
```

The bytes are 256 byte tokens `<|sha_00|>` .. `<|sha_ff|>` (the model writes them in a call; the rows are forced bytes
too); with the call, `<|sha_go|>` and the three reserved tokens (`ans`, `done`, `err`) the block is 261 tokens. The
answer is the digest's 32 bytes.

**The rows.** A block is 68 rows of 12 bytes, `[W A E]`, each word big-endian. Rows 0 .. 3 are the chaining value as
A_{−k}, E_{−k} (k = 4 − r; block 0: the IV; block b > 0: the previous block's pre-row plus its row r + 64, i.e. H + the
final state), so every round reads its state at the same offsets. Row 4 + t is round t: W_t (t < 16: the padded
message's word, read from the call or computed: 0x80, zeros, the bit length in the last block's bytes 62 and 63;
t ≥ 16: σ1(W_{t−2}) + W_{t−7} + σ0(W_{t−15}) + W_{t−16} from rows r − 2, r − 7, r − 15, r − 16), then A_t = T1 + T2 and
E_t = d + T1, with a .. h read from rows r − 1 .. r − 4 (A_{t−1..t−4}, E_{t−1..t−4}) and W_t from its own row. After the
last block, the digest H_i = pre-row + row r + 64 of the last block. 816 forced tokens per block, plus 34.

**The step.** Everything is positional from the latest call marker, `<|sha_go|>` at e: the token forced after position
p is response token o = p − e; block b = o div 816, row r, byte z (thresholds, one level each). Each step makes **36
abs reads** (toolnet's hard heads: the winner 2^21 above every other key, so the integer softmax is exact) whose
targets depend on the case: a round reads its 8 state words and W_t (36 bytes), a schedule byte four words, a pre-row
or digest byte two words, a message byte one byte. Every target is clamped to 0 .. p, so every read is exact at every
position. The step then computes the four candidate words (A_t, E_t, W_t, and the two-word sum) with the same adds
as (a) (limb 32: no value passes through a head; K_t's bits are forms over the row's one-hot), selects the byte by
case and slot, and emits its token from a 256-way one-hot.

**The net** (V = 331: a 70-token base vocabulary and the block): 18,198 wires, 16,353 ReGLU operations, 91,957
nonzero trits, 40 attention heads (the call, the latest non-byte, the carry of the call's values from the go, and the
36 reads), **38 levels**. Silence: every case bit is an AND that includes answer mode (the latest call marker is
`<|sha_go|>`), proved `and_off` / `not_fired` as in calc_net / bignum_net, so outside a response the code and fire are
exactly 0.

**Checked** (the spec `tfs/sha_tool.py` reads the stream as the net reads it, so it says what the net forces also
when a transcript does not follow it):

- the spec followed, against hashlib: the NIST vectors and random messages of 1, 55, 56, 63, 64, 119, 120, 200 and
  333 bytes (`test_spec_against_hashlib`);
- the net against the spec at every position (forced token or exact silence, every read exact): the four NIST
  vectors, a random message among malformed calls (a non-byte inside the call, a go without a call), and a transcript
  with a row byte overwritten (`test_net_*`); run before the PR on "", "abc", 60 bytes: 0 wrong of 857, 854 and 1,730
  positions;
- the net alone, incrementally (`tool_run.py`: the decoder fed the call, then its own forced tokens): see the table.

| message (net alone, decoder) | blocks | forced tokens | digest = hashlib | time (1 core, contended) |
|---|---|---|---|---|
| "", "abc" | 1 | 850 | yes, yes | 6.1 s, 6.2 s (7.1-7.3 ms / token) |
| the 448-bit and 896-bit NIST messages | 2 | 1,666 | yes, yes | 14.7 s, 15.4 s |
| random, 1 / 100 / 300 bytes | 1 / 2 / 5 | 850 / 1,666 / 4,114 | yes | 5.9 / 14.7 / 51.2 s (12.5 ms / token at 300) |
| the I/O log entries below (333-334 bytes, and their results' hashes) | 6 + 1 | 4,930 + 850 each | yes (io_ops.verify) | 78 s per entry |

The decoder's time per token grows with the context (each of the 40 heads attends over it): 7 ms at 850 positions,
12.5 ms at 4,100, in numpy.

A million 'a's is out of reach of (b): the message itself would be 10^6 tokens, and the response 12.75M positions,
against the 16,384 positions of the toolnet layout. `NMAX` = 1000 bytes (16 blocks, 13,090 forced tokens) is the
largest message that fits.

### The trade-off

| | (a) one pass per block | (b) round-serial |
|---|---|---|
| depth | 260 levels (limb 32), 324 (limb 16) | 38 levels |
| context positions per block | 0 | 816 (+ 34 for the digest) |
| nonzero trits | 1.5-1.66M, used once per block | 92k, used at each of 816 positions (75M trit-ops per block) + 40 heads over the context |
| where the state lives | wires | the context (exact attention reads) |
| longest message | any (host-chained; a million 'a's: 157 s) | 1,000 bytes |

So (b) is the form that fits beside a model (the merged model's own depth is unchanged, the side net is 38 levels)
and (a) is the form for proving and for long inputs.

## One use: the I/O log's hash chain in the weights

The in-forward I/O log ([tfs_io_ops.md](tfs_io_ops.md)) chains its entries with result_sha256 = SHA-256(canonical JSON
of the result) and sha256 = SHA-256(prev + canonical JSON of the entry). `scripts/research_sha256/io_chain.py`
computes both hashes of every entry with the tool net alone (one `<|sha|> … <|sha_go|>` transcript per hash; the
host only serializes the entry and hex-encodes the forced digest into the next `prev`) and checks the log with
`tfs/io_ops.verify`, which recomputes every hash with hashlib:

    3 entries (333-334 bytes each: 6 blocks), 17,340 forced tokens, verify ok, 235 s

That is the hash chain computed in the weights, but not yet on the toy: there is no trained toy checkpoint in this
container (the earlier tools' toy runs used `build/tfs_toy3`, not here), so the tool was not merged into a model or
taught to call itself. The tool follows the toolnet pattern, so `tfs.tools` can take it as a `KINDS` entry like
`big`; that registration (a shared file other work was changing) and a merge are left for the toy. Its block is 261
tokens, which takes a toy merged vocabulary past 512 ids (code width 10), as fetch v3 already does.

## The STARK cost

`wire_stark` proves one evaluation of a wire net (one AIR row per term, ~3 KB of prover memory per padded row). The
block circuit at limb 16 is 1.66M rows, 2^21 padded: about 15 GB (scaled from 0.94 GB at 2^17), more than this
machine has. So `sha256_net seg` cuts the block into **17 segments** (the schedule, then 16 × 4 rounds; the last also
adds H), each a net whose public inputs and outputs are the bits between segments, and
`scripts/research_sha256/stark_segments.py` proves and verifies each, then checks the links from the *verified
statements* only (the schedule's input is the message block, each segment's state input is the previous one's output,
each round's W is the message's word or the schedule's output, the IV, the final output = hashlib's digest). Measured
on "abc" (x86-64, `WIRE_STARK_THREADS=1`, `nice`, a shared machine with another single-threaded job beside it):

| segment | rows (padded) | B | proof | prove | verify (incl. setup) |
|---|---|---|---|---|---|
| schedule (48 adds) | 298,272 (2^19) | 18 | 438 KB | 62.3 s | 6.4 s |
| 4 rounds (× 15) | ~84,400 (2^17) | 19 | 364 KB | 11.9-17.8 s | 1.6-2.4 s |
| 4 rounds + H (last) | 98,276 (2^17) | 19 | 366 KB | 12.3 s | 1.6 s |
| **one block** | **1,662,074 (2,621,440)** | | **6.27 MB** | **286 s** | **34.9 s** |

(A first run without `WIRE_STARK_THREADS`, i.e. the prover's default of all 4 cores on a quieter machine: 162 s
prove, 21.7 s verify, the same proofs' sizes.) Peak memory 3.6 GB (the schedule segment). Links ok, the proved digest
is hashlib's. A monolithic proof would be about the same prove time (the cost is ~linear in padded rows: ~110 µs per
padded row here) at 4× the memory; the segments
pay 0.96M rows of padding. Verification without the setup recomputation (a published root per segment net) would be
a few ms per segment (docs/wire_stark.md: polylogarithmic).

### What this implies for TLS in the weights

SHA-256 is the cheapest primitive TLS needs, and this AIR spends 1.66M rows on one compression, ~26k rows per message
byte. Dedicated circuits are far cheaper (a bit-decomposed R1CS SHA-256 compression is commonly quoted at roughly
27-30k constraints, lookup-based AIRs less): wire nets have no native bit decomposition, so every carry is threshold
relus over integer sums. Extrapolated from the measured gadget costs (2-operand add 1,686 rows at limb 16, word xor
320; estimates, nothing below was built):

| primitive | estimate (rows) | basis |
|---|---|---|
| SHA-256, per 64-byte block | 1.66M (measured) | above |
| ChaCha20, per 64-byte block | ~0.67M | 80 quarter rounds × (4 adds + 4 xors) + 16 adds |
| Poly1305, per 16 bytes | ~10k | 13-bit limbs (products < 2^26 for the range checks), 100 limb products, carries by sequential threshold decomposition (deep, cheap in rows) |
| AES-128, per 16-byte block | ~0.55M | 160 S-boxes as 256-way one-hots of the byte's bits (~3.3k rows each) + MixColumns xors |
| GHASH, per 16 bytes | ~0.2M | a GF(2^128) product: 16k ANDs and parities of up to 128 terms |
| X25519 (one scalar multiplication) | ~50M | 255 ladder steps × ~10 field products (20 limbs of 13 bits: 400 limb products + carries, ~18k rows) + the inversion |
| ECDSA P-256 verify (the certificate) | ~100-200M | two scalar multiplications, a general prime |

A TLS 1.3 fetch of a few KB with this prover: the key share (~50M) + the certificate signature (~100M+) + the
transcript hash and the HKDF key schedule (~100 SHA-256 compressions with the certificate chain, ~170M) + the records
(ChaCha20-Poly1305: ~0.7M rows per 64 bytes, ~11M per KB; AES-GCM ~4× that): **0.3-1 billion rows**, at the measured
~100 µs per row about **10-30 core-hours and 1-4 GB of segment proofs per fetch**. That confirms the earlier judgment
(not realistic with this prover); the gap is a few orders of magnitude, which lookup arguments, recursion and GPU
provers (as in production zkTLS systems) close, but those are not wire nets proved row per term.

**Provable fetches still need a notary or a proxy.** Even with every primitive in the weights and proved, the client
holds TLS's symmetric session keys, so it can encrypt and MAC any "server response" it likes: a proof that the net
decrypted a record correctly says nothing about whether the server sent it. A statement about the origin of the data
needs a third party in the protocol: a notary that holds a share of the session keys with the client (TLSNotary-style
MPC), or a proxy that witnesses the ciphertext between client and server, the client then proving in zero knowledge
that the witnessed ciphertext decrypts (under the handshake's keys) to the claimed plaintext. What the weights can
carry is the second half of that: the parse and the hash chain of what was fetched, as here.

## Not verified, and what is left

- The interpreter's export of the full circuit (`stark 16 64`, 16.8 MB) matched the compiled program's byte for byte
  once, by hand (15 minutes); the test compares the 17-round circuit only, to stay short.
- The tests in `tests/test_wire_sha256.py` were written but **not run** here (the user runs the suite); the commands
  they wrap were run by hand, with the results above.
- (b) on a model: not merged, not trained (no toy checkpoint here); no `tfs/tools.py` KINDS entry yet; no guard for a
  call quoted by the filesystem (bignum's: the response continues only after its own row marker); the 1000-byte
  maximum was not run through the net (16 blocks, 13,090 tokens: hours in the numpy decoder).
- Depth: the high limb's thresholds could read a materialized H + c (one level more per round, ~30% fewer trits);
  L could be shared between the two round adds (T1 is common). Not done.
- The STARK numbers are for one block and this research prover (no recursion, no lookups, 40 queries, not audited:
  docs/wire_stark.md's caveats apply).
