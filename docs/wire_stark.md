# wire_stark: STARK proofs of wire-net evaluations

A research spike: prove that a compiled wire net ([wire.md](wire.md): every layer is
`v[idx] = (Wl @ v) * relu(Wg @ v)` with trit matrices over an integer wire vector) maps public
inputs to public outputs, with a transparent STARK (hash-based, no trusted setup). Inspired by
[llm-provable-computer](https://github.com/AbdelStark/llm-provable-computer), which compiles assembly
into a transformer-shaped runtime and proves the *native ISA execution* with a vanilla STARK over a
128-bit prime field (one row per VM step, registers and memory as columns); its README says it does not
prove the transformer inference itself. Here the object proved is the net itself: the trit matrices
are the circuit.

**Statement.** "The net whose canonical text has SHA-256 `H` (its trit matrices, input / constant / output
wires), evaluated over the integers, maps inputs `X` to outputs `Y`." The verifier gets the net file
(or, for a succinct verifier, only `H` and the Merkle root of its preprocessed columns), `X`, `Y` and
the proof.

```sh
uv run python -m tern examples/wire/stark_export.tern gcd gcd.wnet 12 18   # net + trace of one run
cd wire_stark && cargo build --release
./target/release/wire_stark prove  ../gcd.wnet gcd.proof     # proved gcd: ... outputs [6]; 760 rows ...
./target/release/wire_stark verify ../gcd.wnet gcd.proof     # ACCEPT: net 9ed536b5... maps [12, 18] to [6]
./target/release/wire_stark verify ../gcd.wnet gcd.proof --outputs 3   # REJECT
./bench.sh                                                    # the tables below (one JSON line per net)
```

Pieces: `examples/wire/stark_export.tern` (nets `sel`, `cmp`, `ge`, `table`, `max8`, `gcd`, `gcdN`; it
writes the compiled layers' nonzero trits read from the `Wl` / `Wg` matrices and every wire value of one
`w_run`, checked against `w_ref`), `wire_stark/` (Rust, no dependencies: `field.rs` Goldilocks + quadratic
extension, `ntt.rs`, `sha256.rs`, `merkle.rs` trees + Fiat-Shamir transcript, `net.rs` parsing / hashing /
evaluation, `air.rs` the constraint system, `stark.rs` prover / verifier / proof format, `main.rs` CLI),
`tests/test_wire_stark.py`.

## Toolchain

crates.io downloads (`static.crates.io`) are blocked by this environment's network policy (the
index resolves, the crate files get 403), so winterfell / plonky3 / stwo could not be used. The
prover is a self-contained Rust crate instead (~2300 lines with tests): a Python STARK would have been too
slow to measure anything at BitLinear sizes. Everything (field, NTT, SHA-256, Merkle, FRI) is
written from the textbook constructions (ethSTARK / winterfell style DEEP-ALI + FRI) and is not
audited. Single-threaded by default in the benchmarks; `WIRE_STARK_THREADS` uses more cores.

## Field

**Goldilocks**, p = 2^64 − 2^32 + 1: native 64-bit arithmetic, two-adicity 32 (NTTs up to 2^32
points), and wire values of an int64 net fit as signed residues if they stay below p/2 ≈ 2^63.
The trace lives in F_p. Every random challenge (LogUp α, β; constraint mixing; the out-of-domain point
z; DEEP and FRI folding coefficients) lives in the quadratic extension F_p[u]/(u² − 7) (~2^128), so the
algebraic soundness terms are ~ (degree · rows) / 2^128 rather than / 2^64. M31 would need limbs for
int64-range wire values and a degree-4 extension; at these value sizes (a few bits to 2^30) M31 with
2-limb values would also work and would be faster per operation, but Goldilocks keeps the AIR simplest.

## The AIR

One row per **term**: (operation, source wire) pairs, after merging the left and gate forms (a wire read
by both forms is read once, with a trit for each). Operations follow one another; rows are padded to a
power of two (at least 16).

| columns | kind | meaning |
|---|---|---|
| `FIRST`, `LAST` | preprocessed | first / last term row of an operation |
| `QREAD`, `SRC` | preprocessed | the row reads wire `SRC` |
| `WL`, `WG` | preprocessed | the trits of `SRC` in the left and gate forms (−1, 0, 1) |
| `DST`, `MULT` | preprocessed | on `LAST` rows: the wire written, and how many times it is read |
| `X` | main | the value of wire `SRC` |
| `L`, `G` | main | running sums of `WL·X`, `WG·X` within the operation |
| `OUT` | main | on `LAST` rows: the operation's value |
| `S`, `R` | main | sign bit of `G`, and `R = relu(G)` |
| `SL` | main | sign bit of `L` |
| `A_0..A_{B-1}`, `LA_0..LA_{B-1}` | main | bits of \|G\| and \|L\| |
| `Z` | aux (F_p², after α, β) | LogUp running sum |

Constraints (cyclic over all rows, `p` = previous row; all degree ≤ 3, so the composition polynomial has
degree < 2n and is committed as two pieces H0, H1):

```
L = (1 − FIRST)·L_p + WL·X                 G = (1 − FIRST)·G_p + WG·X          (accumulate)
LAST·(G − (2S − 1)·Σ A_k 2^k) = 0          LAST·(R − S·Σ A_k 2^k) = 0           (relu: sign + magnitude)
LAST·(L − (2SL − 1)·Σ LA_k 2^k) = 0                                             (range of L)
LAST·(OUT − L·R) = 0                                                            (the ReGLU)
S² = S,  SL² = SL,  A_k² = A_k,  LA_k² = LA_k                                   (bits)
(Z − Z_p + Δ/n)·d_r·d_w = QREAD·d_w − MULT·d_r                                  (LogUp)
    d_r = α − (SRC + β·X),   d_w = α − (DST + β·OUT)
```

**Wiring** is a LogUp lookup (a read-only memory): every read `(SRC, X)` must hit the one write
`(DST, OUT)` of that wire, which carries `MULT` = its number of reads. The cyclic running sum forces
Σ_rows (QREAD/d_r − MULT/d_w) = Δ, where Δ is computed by the verifier from the public table
entries: inputs and constant cells as writes (with their read counts) and the claimed outputs as reads,
Δ = Σ_{inputs, consts} reads(w)/(α − w − β·v) − Σ_outputs 1/(α − o − β·y). So the statement's inputs
and outputs enter the proof only through Δ (no boundary constraints), the trace has no rows for inputs
or constants, and row order is free: the topological order is not enforced and not needed, because each
wire has exactly one write. A row-per-term layout handles any fan-in (the `table` net's final sum has 5
terms, a BitLinear row 366) with one constraint set.

**Weights** are preprocessed columns: fixed by the net, interpolated and committed by the verifier's
setup (a Merkle root over their low-degree extension). The proof opens them at the query points like
any trace column, so a verifier that keeps only (H, root) is succinct; this implementation recomputes
the setup from the net file (the "verify setup" column below). Flipping a trit changes the root, and the
transcript, and the proof fails even with the hash check disabled (`--no-hash-check`).

**Why the range checks make the integer statement sound.** On a `LAST` row, `|L| < 2^B` and
`0 ≤ R < 2^B` as integers, so `OUT = L·R` is the image of an integer below 2^(2B). Inputs and constants are
checked below 2^(2B) by the verifier. An affine form of at most K terms (the net's maximum fan-in) of
such values is below K·2^(2B) as an integer; the verifier requires K·2^(2B) < p/2, so the field sum is the
integer sum, and then `G = ±|G|` with `|G| < 2^B` means `R` really is `relu(G)` (and `S` is forced: `G > 0`
needs `S = 1`, `G < 0` needs `R = 0`). Every wire therefore holds the integer the net computes, and the
claimed outputs are the true ones. `B` is the prover's choice (the smallest that fits this run, a public
parameter); an honest run with a larger sum just cannot be proved with that B (`--bits`).

## The protocol

Blowup 8 (coset 7·⟨ω_8n⟩), SHA-256 Merkle trees whose leaf j holds the rows at j and j + 4n (the two
points FRI folds together, so a query opens one leaf per tree), transcript: statement, preprocessed root
→ main root → α, β → aux root → γ (constraint mixing) → composition root → z → out-of-domain values (all
columns at z, main and Z also at z·ω⁻¹, H0 and H1 at z) → DEEP coefficients → FRI (fold by 2 with a
random coefficient per layer, layers committed, stop at degree ≤ 8 and send those coefficients) → 40
query positions. The verifier checks C(z) = H0(z) + z^n·H1(z) from the out-of-domain values, then per
query the Merkle openings, the DEEP quotient at both points, and every FRI fold down to the final
polynomial.

## Results

`wire_stark/bench.sh` (x86_64, 1 thread, release build; machine shared, timings ±30%). Columns: 8
preprocessed + main + 2 (LogUp, F_p²) + 4 (H0, H1); constraint degree 3; 40 queries.

| net | wires | ops | trit weights | rows (n) | B | main cols | constraints | proof | prove | verify (+ setup) |
|---|---|---|---|---|---|---|---|---|---|---|
| `a > 4 ? 10 : 12` (a = 5) | 11 | 5 | 16 | 16 (16) | 4 | 15 | 17 | 51 KB | 1.4 ms | 2.0 ms (+0.3) |
| `a <=> b` (3, 7) | 7 | 3 | 12 | 11 (16) | 3 | 13 | 15 | 50 KB | 1.0 ms | 1.7 ms (+0.3) |
| `[28, -44, 0, 60, 7][i]` (i = 3) | 32 | 20 | 85 | 83 (128) | 6 | 19 | 21 | 102 KB | 9.9 ms | 4.0 ms (+2.2) |
| max of 8 | 23 | 14 | 42 | 42 (64) | 5 | 17 | 19 | 83 KB | 4.6 ms | 3.1 ms (+1.1) |
| gcd, 20 steps unrolled (12, 18) | 244 | 240 | 760 | 760 (1024) | 5 | 17 | 19 | 159 KB | 47 ms | 4.0 ms (+11) |
| BitLinear 64×64, int8 x | 129 | 64 | 2814 | 2814 (4096) | 10 | 27 | 29 | 212 KB | 0.33 s | 8 ms (+63) |
| BitLinear 128×128 | 257 | 128 | 11033 | 11033 (16384) | 11 | 29 | 31 | 265 KB | 2.0 s | 12 ms (+0.28 s) |
| BitLinear 256×256 | 513 | 256 | 43958 | 43958 (65536) | 12 | 31 | 33 | 324 KB | 5.6 s | 15 ms (+0.93 s) |
| BitLinear 512×512 | 1025 | 512 | 175359 | 175359 (262144) | 13 | 33 | 35 | 391 KB | 28.4 s | 34 ms (+3.6 s) |

(BitLinear: `wire_stark bitlinear M K`, a synthetic M×K trit matrix of density 2/3 from a fixed PRNG,
inputs uniform int8, each output a plain sum gated by the constant 1; "trit weights" includes that gate
trit. 512×512 with 4 threads: 15.2 s. The per-phase profile, `WIRE_STARK_PROFILE=1`, for 256×256 on one thread:
main-trace extension + Merkle 49%, composition 20%, DEEP 14%, LogUp column 7%, FRI 7%.)

Proof size is dominated by Merkle paths (each query opens 4 trees plus one per FRI layer, ~30 hashes
deep at 2^18 rows); batching paths / Merkle caps would roughly halve it. Verification is
polylogarithmic once the setup root is known. Prover cost is ~80-120 µs per padded row on one core
(~47 columns × blowup 8), roughly linear in rows.

**Tampering** (all rejected, `tests/test_wire_stark.py` checks the first five):

| tamper | where it fails |
|---|---|
| a wrong claimed output, or other inputs, with an honest proof | the transcript differs: constraints fail at z |
| a prover claiming a wrong output (`--tamper output`) | Δ no longer balances the trace: the composition is not a polynomial, fails at z |
| a wrong intermediate wire value (`--tamper value:W`, also via the .wnet trace) | `OUT ≠ L·R` on its row and every read of it: fails at z |
| a flipped weight in the net file | hash mismatch; with `--no-hash-check`, the preprocessed root differs: fails at z |
| an honest proof for the flipped net, verified as the original | the same (a flip that leaves this run's values unchanged still changes the net) |
| every single-bit flip of the `sel` proof (51,716) / every 3rd byte of the `gcd` proof (52,954) | none accepted: Merkle openings of each tree, FRI layer openings, FRI final polynomial, OOD check, parse errors, the B / public-value bound (`wire_stark flipall`) |

## Extrapolation to the integer model (estimate, not measured)

What is measured: one ternary BitLinear 512×512 with int8 inputs = 175k trace rows, 28 s on one core,
391 KB, 34 ms to verify. Everything below scales that, under stated assumptions.

**Matvecs.** With this layout the cost is one row per nonzero weight. The trit itself is free in the
constraint (`WL·X` with a public `WL` is the same degree-2 term as any public coefficient), so ternary
weights save nothing on the multiply in a preprocessed AIR; what they save is range: |W·x| ≤ K·127 for int8
x, so `B` = 13-17 bits, where int8 weights would add 7 bits to every accumulator. Where trits really are
cheap is a **private** model (weights as committed witness columns): a trit is checked by one cubic
constraint `w(w − 1)(w + 1) = 0`, an int8 weight needs a range check.

The 91M model (D = 768, F = 2048, 12 layers, 12 heads, V = 8192; docs/integer_training.md), one decode
step at context T = 512, assuming 2/3 of the trits nonzero:

| part | per layer | rows (this AIR) | what the AIR needs beyond the wire gadgets |
|---|---|---|---|
| BitLinear q, k, v, o, gate, up, down: 7.08M trits | 4.72M | 56.6M (12 layers) | nothing new (this is exactly what was measured) |
| rescale `sat(rshr(acc·c, shift))`, ~8k outputs | ~30k | 0.4M | a witness × witness product; `rshr` = `v + 2^(s−1) = q·2^s + r` with `0 ≤ r < 2^s` (32-37-bit range check); `sat_b` = `lo + relu(v − lo) − relu(v − hi)`, two of this AIR's relu gadgets |
| `inorm` (RMSNorm + absmax quantize), 4 vectors | ~20k | 0.25M | products, `max |v|` (relu chains), one `isqrt` (witness r with r² ≤ m < (r + 1)²: two range checks), divisions (`num = q·den + r`, `0 ≤ r < den`: two range checks), `bitlen` (bit decomposition or lookup) |
| RoPE | ~3k | 0.04M | 4 products by table constants, `rshr` 14 bits, `sat16` |
| attention q·k and p·v, 12 heads × 512 × 64 × 2 | 0.79M | 9.4M | witness × witness products (a mul row instead of a trit term) |
| integer exp + softmax, 12 × 512 | ~40k | 0.5M | `z = (−d) // LN2_S` (division), cubic Horner (3 products, 3 `rshr` 16), `rshr(y, z)` with variable z: a 41-entry lookup of 2^z plus a range check of `r < 2^z`; `p = ((e << 15) + S/2) // S`: division with `r < S` (~45 bits) |
| SiLU, 2048 per layer | 2k | 0.03M | a LogUp lookup into a 65,536-entry preprocessed table (x, silu(x)): the table costs 2^16 rows once |
| tied head, 8192 × 768 int8 × int8 | — | 6.3M | int8 public coefficients instead of trits (same row cost), `rshr` + `sat32` per logit |
| **total** | | **≈ 73M rows** | |

At the measured ~100 µs per padded row and core: **≈ 2 hours of one core per token** (about 1 hour on 4 cores: the measured 4-thread speedup is 1.9×)
for one monolithic proof, which would also need ~3 KB of extension data per row (≈ 200 GB): in practice
one proof per matrix (gate / up ≈ 1.05M rows, padded to 2^21: ≈ 3-4 min, ~6 GB) plus one for the nonlinear parts, aggregated or
just shipped together (~85 proofs × ~450 KB ≈ 40 MB per token). The `smoke` model (D = 128, F = 352, 2 layers,
V = 8192) is ≈ 1.6M rows per token (0.27M BitLinear, 0.26M attention, 1.05M int8 head): ≈ 3-4 min on one
core, ~6 GB, within reach of this prover once the nonlinear gadgets exist.

The range checks are what the integer spec adds over wire nets: every `rshr` drops 11-37 bits that must
be range-checked, every saturation is two relus, and the softmax / norm divisions need 31-45-bit
remainders. With this AIR's bit columns that would be up to ~45 extra columns on those rows; the right
tool is a LogUp range check against a 2^16-entry table (2-3 limbs per value), sharing the lookup argument
the wiring already uses.

**How far is this from a practical prover?** Order-of-magnitude levers, none implemented: (1) layout —
the bit columns are used only on `LAST` rows (one row in ~350 for a BitLinear row), so moving the
relu / range part to its own table (or to a lookup) and packing 4-8 reads per row would cut cells per
weight by roughly 4-10×; (2) for the matvecs, a sumcheck / GKR argument over the fixed trit matrix proves
y = W·x with O(nnz) field additions and no per-weight commitment at all, which is where trits pay off
(multiplying by ±1 is an addition); (3) engineering: SIMD / GPU NTT and hashing, a faster hash
(Poseidon2 / Blake3), smaller fields (M31 / BabyBear) with circle or extension-field FRI as in stwo / plonky3.

## Limits and security caveats

- **Soundness parameters.** Blowup 8, 40 queries, no proof-of-work grinding. Under the usual conjecture
  (FRI behaves like random codes up to capacity) that is ~120 bits; the proven bounds are much lower:
  ~33 bits in the unique-decoding regime (δ = (1 − ρ)/2 = 0.4375 per query) and ~60 bits up to the
  Johnson bound. For 100 proven bits use ~120 queries (unique decoding; ~67 with the Johnson-bound analysis) via `--queries`, or add grinding. The algebraic terms
  (LogUp, DEEP, constraint mixing) are ~ (rows · degree · constraints) / 2^128, negligible.
- **Not zero-knowledge.** The trace is not masked: openings and out-of-domain values leak information
  about the wire values. The statement is about a public net and public inputs, so this only matters for
  a private-input use.
- **Not audited.** Field arithmetic, NTT, SHA-256 (tested against FIPS vectors), Merkle trees, transcript and
  FRI are hand-written for this spike. The proof format checks lengths and canonical field elements; a
  flip of every bit of a small proof and every third byte of a medium one is rejected.
- **The verifier recomputes the setup** (the preprocessed columns' extension, O(n log n)) from the net file
  each time; a deployment would publish the root once per net.
- **Nets**: one evaluation per proof, exact integers only; `B` must satisfy fan-in · 2^(2B) < p/2 (B ≤ 26
  for fan-in 512), i.e. wire values up to ~2^52, beyond which values would need limbs. The trace is at
  most 2^28 rows in this format; memory is ~3 KB per row.
- **The AIR does not enforce layer order** (it does not need to: one write per wire, read by value), so
  the same proof says nothing about the layer schedule, only about the function.
