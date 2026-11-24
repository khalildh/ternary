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

## Per-tick proofs of the recurrent ReGLU toy

The [recurrent ReGLU toy](tfs_packed_reglu_toy.md) is one fixed program of 5,908,241 gates `v[o] = (Σ ±v) · relu(Σ ±v)`
(checked int64, ±1 edges, int64 constant cells) applied once per microtick to a 170,370-value state. This section
proves **real runs of it, tick by tick**: for tick t, "the program with SHA-256 H (and the range widths with SHA-256
H_w), applied to the state committed by root r_t, produces the state committed by r_t+1", and a chain verifier checks a
run from the public prompt to the final state and its answer. It is the "per-tick STARK proof of a real run" of
[the paper's reviewer list](prior_art_reglu.md).

```sh
uv run python -m tfs.reglu_weights                                       # the archives (Hugging Face, SHA-256 checked)
uv run python -m tfs.reglu_stark_export program                          # build/reglu_stark/inline.rprog (136.7 MB)
uv run python -m tfs.reglu_stark_export run '["leaf",2,3,0]'             # S_0..S_55 of a real run (IncrementalPackedNetwork)
uv run python -m tfs.reglu_stark_export run '["chain",2,3,0,4]'          # S_0..S_313
cd build/reglu_stark; W=../../wire_stark/target/release/wire_stark
$W reglu-calibrate inline.rprog leaf.states chain.states --out inline.widths --slack 20   # widths from 368 real ticks
$W reglu-setup inline.rprog inline.widths --out inline.setup             # preprocessed roots (47 s, 3.0 GB)
WIRE_STARK_THREADS=6 $W reglu-prove inline.rprog inline.widths inline.setup leaf.states --from 0 --to 55 --dir leafp --resume
$W reglu-verify inline.rprog inline.widths inline.setup leafp/tick_00{00..54}.proof \
   --prompt 0,12,25,15,26,16 --limit 160 --final leaf.states:55 --answer 56 --halt regs:13 [--recompute-setup]
```

Pieces: `tfs/reglu_stark_export.py` (Python glue: it reads the `.npz` archives and drives the Python `Run` shell and its
C executor, which tern cannot load; it also builds the small test program), `wire_stark/src/reglu.rs` (program format,
checked int64 evaluation, S_0 from a prompt, the answer from a state), `seg.rs` (the segmented STARK), `reglu_air.rs`
(layout, bound analysis, witness), `reglu_tick.rs` (commands), `tests/test_reglu_stark.py`. `reglu-commit PROG WIDTHS STATES [--check]` prints a
states file's commitments without proving and, with `--check`, whether the widths cover every value of its ticks (used
by [the ReGLU kit](reglu_kit.md)). crates.io downloads work
on this machine now (`static.crates.io` answers 200), but the prover stays dependency-free like the rest of the crate.

### Arithmetization

**Rows.** The gate form is the existing AIR's `OUT = L · relu(G)`, but that layout (one row per term, bit columns on
every row) would need ~16 M rows per tick, each with ~130 bit columns at 62-bit values. Instead:

- Only the **cone of the next state** is proved (gates feeding `yw[:n_state]`): 5,908,238 gates (3 feed only observers).
- **Constants are folded**: reads of constant cells (and of never-written wires, which hold 0) become per-gate
  preprocessed offsets LC, GC. 3,886,129 gates (66 %) then have a *static* gate form, so R = relu(GC) is a preprocessed
  constant and needs no sign proof. 9,546,076 dynamic reads remain.
- **Gate rows** read two terms each (a wire in both forms is read once, with two coefficients); L and G accumulate
  over a gate's rows (FIRST / LAST), and on its last row `OUT = L · R`: 6,107,882 rows. Columns: 17 preprocessed
  (sources, coefficients, offsets, flags, DST, read count), 6 main (X0 X1 L G R OUT), 4 aux in F_p² (3 LogUp helpers
  for 6 fractions and the running sum), 4 composition.
- **Range rows** check one value `V = (2S − 1) · Σ_j C_j 2^16j`, the four limbs looked up in a limb table, and write
  `R = S · M` back: every dynamic G (2,022,111: relu's sign), and where the bound analysis needs them 6,421 L sums and
  809,551 gate outputs, plus all 170,370 state inputs: 3,008,453 rows (7 preprocessed, 7 main, 4 aux, 4 composition).
- A **limb table** of 2^18 rows: for each class k ≤ 16 the values 0..2^k − 1, and class 17 = 0..2^14 inclusive, with
  the prover's multiplicities. A limb is looked up as (class, value), the class in the key slot (preprocessed) and the
  limb in the value slot. (A single key `class · s + limb` would let a free limb reach another class's entries; that
  was caught in review and fixed before the measured runs.)
- **State segments**: state-in writes (fw[i], S_t[i]) with the program's read counts, state-out reads (yw[i], S_t+1[i]);
  each has a single main column, so its Merkle root is the **state commitment**.

One LogUp over (key, value) pairs ties it together: wires, the virtual keys DST + 2^32 (G), + 2·2^32 (R), + 3·2^32 (L),
and the limb classes. One tick = 12 segments of at most 2^20 rows (6 gate, 3 range, table, state in, state out),
10,223,616 padded rows. This is not a phase split: the gates are cut into consecutive blocks of 2^20 rows, and since the
LogUp challenges α, β are drawn after **all** segments' main traces are committed, a read in one segment is matched by
a write in any other. Each segment is then a DEEP-ALI + FRI STARK as above (blowup 8, 40 queries) with its own sum
Δ_s; the verifier checks Σ Δ_s + Δ_public = 0 (Δ_public: constant cells read directly by the next state). The prover
commits all main traces in a first pass (38 s), then proves segment by segment, so its memory is one segment's.
(Proving only the gates a phase activates was not used: an unchanged or gated-off gate still has to be shown to be so.)

**Soundness over Goldilocks.** Honest values are large: over 368 real ticks (the leaf and chain conversations) the
largest |L|, |G| and |out| are exactly 2^62 (the arithmetic circuits' `1 << 62` constants), and on the leaf run alone 1.29 M (gate, tick) pairs
have bits(L) + bits(R) of 63 or 64. A uniform bit width does not work (a sum of two 2^62 values already nears p). So:
static bounds. Every dynamic wire w gets a bound B(w) (state inputs: their range check; gate outputs: B(L) · B(R), or
their own range check), and `analyze` checks, from the program and the widths file alone (the verifier runs it):

- (C1) every range-checked value has A + bound(code) < p, where A = Σ |coeff| · B(src) + |constant part| bounds its
  true integer: then the field value's sign/magnitude decomposition *is* the integer (so R = relu(G) exactly);
- (C2) every gate has B(L) · B(R) ≤ (p − 1)/2: then OUT = L · R in F_p is the integer product;
- (C5) every proper prefix of each form, in the C executor's edge order, is bounded below 2^63, and every full sum is
  range-checked or bounded below 2^63: the checked int64 executor would not have failed.

Width codes c ≤ 62 prove |x| < 2^c; c = 63 proves |x| ≤ 2^62 + 2^48 − 1. `reglu-calibrate` checks each dynamic G at its
measured width, then adds L and output checks (an output when its static bound exceeds its measured width by 2^20,
`--slack 20`) until `analyze` passes: **0 failing gates**. Any widths that pass are sound; wrong ones only make an
honest run unprovable (the prover warns, and the proof does not verify). So an accepted chain means: every proved wire
is the exact integer the program computes, no int64 overflow occurs anywhere (partial sums in the executor's order
included), and each S_t+1 is exactly the state prefix `PackedNetwork.step` returns from S_t, before any dtype narrowing
(the exporter checks that the Run shell's narrowing is lossless on the run).

**Chaining.** The state commitment is the Merkle root of the state column's low-degree extension (2^18 rows, blowup 8,
zero padding forced by a constraint). Tick t's state-out root must equal tick t+1's state-in root; the verifier builds
S_0 from the public prompt and budget exactly as `Run.run` does (`p[:len] = prompt`, `prompt_length`, `budget`),
computes its root, computes the root of the given final state S_T, reads S_T's answer as `region.Clock.public_answer`
does and compares it with the claimed one (`--answer`), and with `--halt regs:13` requires S_T's halt register
(`region.REGS`' last) to be set. Binding: equal roots are the same codeword, and a codeword FRI accepts is close to a
unique low-degree polynomial in the unique-decoding regime (the same caveat level as the FRI soundness above).

### Results (M4 Pro, 24 GB, shared; 6 threads, release build)

**A whole conversation is proved**: all 55 microticks of the leaf conversation `["leaf",2,3,0]` (prompt
`0 12 25 15 26 16`, budget 160), from the S_0 the verifier builds from the prompt to S_55, whose answer is the public
answer `[56]` (what the executor's run published, 2 + 3 in book 0's code) and whose halt register is set:

```
ACCEPT: program b020ab375b0c631b (55 ticks, 275938740 proof bytes) maps S_0 a7879b511abf452b to S_T 26bf0c6fecd845d0;
        answer Some([56]), halted (regs[13] = 1) (11.0 s)
```

| | measured |
|---|---|
| program | 5,908,241 gates, 15.6 M edges, 6,091,150 wires, 12,538 constants; state 170,370 values |
| one tick | 12 segments, 10,223,616 padded rows (6.11 M gate + 3.01 M range rows) |
| setup (verifier, once per program + widths) | 47 s, 3.0 GB peak |
| prove one tick, machine otherwise quiet | **283 s** median of ticks 0–40 (280–288 s on all but 3 of them); main commitments 38 s, gate segment 26 s, range 24 s, table / state 5 s each |
| prove the conversation | **16,964 s = 4.71 h** of prover time (the sum over the 55 ticks of each tick's first proof); 55 × 283 s = 4.33 h on a quiet machine. Ticks 41–54 took 297–391 s: other jobs (load average ~11), and from tick 48 duplicate provers (below) |
| prover peak memory | 5.3 GB RSS, 6.4 GB footprint (per process, measured on ticks 0–4 with the same binary and parameters) |
| proofs | 5,017,068 bytes per tick; **275,938,740 bytes** for the conversation |
| verify the conversation | **11.0 s** (2.1 GB RSS): ≈ 0.17 s per tick + ~1.9 s for loading, the bound analysis and two state roots; 68.5 s with `--recompute-setup` (54.5 s of it the setup) |

Each proved S_t+1 equals the recorded IncrementalPackedNetwork state bit for bit (the prover's own checked evaluation is
compared with it before proving), and every tick's segments satisfy their constraints. The halt register is first set
in S_54; the last tick (S_54 → S_55, the one after which the Run shell sees `stopped`) leaves the state unchanged, as
the program freezes a halted state.

Rejected on the whole chain: a claimed answer 57; a final state from before the halt (ticks 0–52 to S_53 with
`--halt`: "has not halted"); another prompt (2 + 4); tick 30 missing; ticks 30 and 31 swapped; tick 0 replaced by a
prover claiming a wrong S_1 (one value + 1: "the LogUp sums of the segments do not balance") or by one with one wire
value + 1 ("constraints do not hold at the out-of-domain point"); 13/13 single-bit flips spread across tick 40's proof.
Earlier, on the 5-tick prefix: a final state S_4 or S_6 given for S_5, another budget (150), 13/13 flips in tick 2.
The small test program (`tests/test_reglu_stark.py`, 9 tests, ~40 s) also covers another program (one edge sign
flipped: the setup and then the proofs name the wrong hash), widths that fail the bound analysis, the halt check and
`--resume`.

**How the run went.** One process under `scripts/research_smol/memguard.sh` (MIN_FREE = 30, nice), resumable
(`--resume` skips ticks whose proof exists; proofs are written whole and renamed). memguard stopped it three times when
other jobs pushed free memory below 30 %; it was resumed each time. A lesson for long runs: the first runs were wrapped
in `/usr/bin/time -l`, and memguard's kill reached `time` but not the prover under it, so the old prover kept running
beside the resumed one (ticks 48–51 were proved twice or three times, identically; the duplicates were killed at
23:14). Run the prover directly under memguard.

**Not run (extrapolated):** the chain task `["chain",2,3,0,4]` is 313 microticks: ≈ 313 × 283 s ≈ **25 hours** on a
quiet machine, 1.57 GB of proofs, ≈ 55 s to verify. The calibrated widths cover it (they were calibrated on this run
too).

### Limits of the per-tick proofs

- Everything in **Limits and security caveats** applies per segment (blowup 8, 40 queries: ~120 conjectured bits, far
  fewer proven; not zero-knowledge; not audited).
- **Per tick, not aggregated**: a conversation is a list of 5 MB proofs, verified one by one; there is no recursion.
- **Widths are part of the statement** and are calibrated on the runs that are proved: soundness does not depend on
  them, completeness does.
- **The statement covers the state**, not the observer outputs (`yw[n_state:]`) the Run shell uses for traces; and it
  proves S_0 → S_T for the given T and, with `--halt`, that S_T has halted, not that no earlier state had (that would
  need the intermediate states, which only their commitments represent).
- **Cost**: the prover recomputes every segment's preprocessed extension each tick; caching it, Merkle caps, a smaller
  limb table and a faster hash are the obvious next savings. The incremental executor's observation (~70 % of gates
  unchanged per tick) does not transfer directly: an unchanged gate still has to be shown unchanged.
