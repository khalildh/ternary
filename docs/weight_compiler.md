# Weight compiler: a trit layer as code with no weight arrays

**Status: provisional** — the op-count headline (3.8x fewer additions at 1024²) is on random matrices at the trained density; no real checkpoint's layers have been measured. On a tiny model trained for this audit (d 64, 400 steps) the trained matrices compile like random ones of their density. See [research_status.md](research_status.md).

**Question.** With trit weights, every output of y = W x is a sum and difference of a subset of
the inputs. Rows share sub-sums, so the layer can be computed with fewer additions than W has
nonzeros. Can a ternary layer be compiled into straight-line code with **no weight data** that
does **less arithmetic than the weights**, and is that code faster or smaller than running the
weights?

**Answer (measured, details below).**

- **Op count: yes.** Naive code needs one addition per nonzero, 0.67 per weight at the trained
  density (about 1/3 zeros). On random matrices at that density, RSR + CSE needs **0.177 per
  weight at 1024 x 1024**, 3.8x fewer, and **0.161 at 2048** (4.1x). The gain grows like log n.
  It shrinks at sparser densities (2.5x at 1/3 nonzero, 1024). Structured matrices gain far more:
  7-25x. A counting argument says most random trit matrices of this density need at least 0.049
  additions per weight at 1024. At most ~3.6x is left to find.
- **Wall time: no, against a real SIMD int8 kernel.** On this x86 box (AVX-512), the compiled code
  beats a plain int8 C loop (1.4-2.5x at 256-1024) and a scalar version of the repo's 3-trit
  table-lookup kernel (2.5-8x). It loses to a straightforward AVX-512 VNNI GEMV that reads the
  weights: **8x slower at batch 1** and **3.3x at batch 16** (1024 x 1024). The compiled code only
  wins with tiny layers at batch 16. One addition of compiled code costs about as much as one
  `vpdpbusd`, which does 64 multiply-adds; 3.8x fewer operations can't make up for 64x less work
  per instruction.
- **Size: no, by a wide margin.** As x86 machine code, the program is **9-43x the size of the
  weights packed at 1.6 bits per trit** (`.t5`), and 7-9x even the 2-bit packing at 512-1024. Even
  an ideal encoding of the program (operand ids of ⌈log2 nodes⌉ bits) needs 4.0 bits per weight at
  1024 (rsr+cse) against the weights' 1.6. Trit-weight inference is bound by memory traffic, so
  this settles it: **the weights are the compressed form of this computation**, and code is the
  large one. The counting argument says the same thing: a program can't be smaller than the
  log2 3 bits per weight it has to encode.

The code is `tern/wcomp.py` (compilers, emitters, benchmark, CLI) and `tern/wcomp_cse.c` (the
greedy CSE core). The tests are in `tests/test_weight_compiler.py`.

## Method

### Programs

A compiled layer is a straight-line program over **nodes**. Nodes 0..k-1 are the inputs. Temp
node k + j is `node(a_j) ± node(b_j)`, one addition. Each output is a signed sum of nodes:
`y_i = Σ ±node`, with r terms costing r − 1 additions. Negation is free, because it folds into
the sign of the consumer. **Additions** = temps + Σ_rows (terms − 1). This is the whole cost
model. There are no multiplies and no weight data: W exists only as the program's structure.

`Program.eval` runs a program exactly on int64 vectors. Every compiler is checked against `W @ x`:

- **exhaustively** on tiny matrices (k ≤ 9). Every input in {-1, 0, 1}^k is tried, and a linear
  map that agrees with W on the unit vectors is W.
- on random **int8** vectors and the extremes ±127 / −128 for larger ones (up to 1024 x 1024 here).

### The four compilers

| method | what it does |
|---|---|
| `naive` | one add / sub per nonzero, per row |
| `cse` | **greedy signed-pair CSE.** The signed pair (a, b, s) is in every row that holds a at sign σa and b at sign σb with σa·σb = s. A row and its negation therefore match the same pair, so sign flips are shared for free. Repeat: take the pair found in the most rows, make t = a + s·b, and replace σa·a + σb·b by σa·t in those rows. Stop when no pair is in two rows. Each merge saves (count − 1) additions. |
| `rsr` | **blocked Four-Russians / RSR.** Split the columns into blocks of b. For each block, take the distinct patterns the rows use (in {-1,0,1}^b, sign-normalized so a pattern and its negation share one node). Build each needed pattern's sum with **one** addition from a smaller pattern, preferring one that already exists, so the table costs at most one addition per needed pattern. A row then adds one node per nonzero block. b is chosen per matrix (best of 1..10; 4-7 on the random matrices here). |
| `rsr+cse` | `rsr` tables, then the greedy CSE over the rows' sums of block nodes. Sub-sums that span blocks get shared too. b is the best of 2..5. |

The greedy is the classic one for multiple-constant multiplication (below). Implementation details:

- **Pair counts never grow.** Pairs between old nodes only lose rows, and a new node's pairs are
  created with their final count. So pairs seen in fewer than two rows are never stored. The best
  count only falls, which allows a bucket queue with a falling max pointer.
- **The C core** (`tern/wcomp_cse.c`) keeps a hash of (row, node) → position and lazy occurrence
  lists. It is built with the system C compiler on first use (into `build/wcomp/`) and called
  through ctypes. `cse_py` is an independent plain-Python greedy (it recounts every step) for tiny
  inputs. The tests check both.

### Lower bound

Most random matrices cannot be done much better. A program with A two-input additions over
N = k + A nodes, with m signed outputs, is one of at most (2N²)^A (2N)^m programs. Distinct
matrices need distinct programs. So A must satisfy A·log2(2N²) + m·log2(2N) ≥ log2(number of
matrices). At a fixed density d, the number of matrices is C(mk, d·mk)·2^(d·mk).
`counting_lower_bound` solves this for A. It is a bound for **most** matrices, not for every
matrix: structured matrices can go far lower.

## Related work

These are the ideas this builds on. Each one is checked; no citation here is from memory alone.

- **Four Russians.** V. L. Arlazarov, E. A. Dinic, M. A. Kronrod, I. A. Faradzev, "On economical
  construction of the transitive closure of an oriented graph", Doklady Akad. Nauk SSSR 194(3), 1970.
  It splits a Boolean matrix into blocks of t ≈ log n columns, precomputes all sums of each block,
  and so saves a log factor. `rsr` is this idea with ternary patterns, building only the patterns
  that occur.
- **RSR.** M. Dehghankar, M. Erfanian, A. Asudeh, "An Efficient Matrix Multiplication Algorithm
  for Accelerating Inference in Binary and Ternary Neural Networks", ICML 2025 (arXiv:2411.06360),
  with a kernel follow-up "RSR-core" (VLDB 2026, arXiv:2603.27462). Fixed binary or ternary weights
  are preprocessed into indices for an exact matrix-vector product that is faster by a log factor.
  `rsr` here is a blocked Four-Russians compiler in that spirit, emitted as code. It is **not** a
  reimplementation of their algorithm or kernels.
- **Table-lookup ternary kernels.** T-MAC (J. Wei et al., arXiv:2407.00088) and bitnet.cpp
  ("1-bit AI Infra: Part 1.1, Fast and Lossless BitNet b1.58 Inference on CPUs", J. Wang et al.,
  arXiv:2410.16144) precompute, per group of activations, the sums for every weight pattern. Each
  row then looks them up. The repo's own NEON kernel (`matvec_luts` in `tern/rt.c`) works this way
  with groups of 3 (27 patterns). In this cost model it is `rsr` with b = 3 and a data-driven row
  pass: about 1/3 addition per weight plus the tables. The benchmark's `lut3` is a scalar C version
  of the same method.
- **Multiplication-free ternary inference.** Ternary weights turn matmul into additions and
  subtractions: BitNet b1.58 (S. Ma et al., arXiv:2402.17764) and "Scalable MatMul-free Language
  Modeling" (R.-J. Zhu et al., arXiv:2406.02528).
- **CSE for constant multiplication (MCM, adder graphs).** R. Hartley, "Subexpression sharing in
  filters using canonic signed digit multipliers", IEEE TCAS-II 43(10), 1996. Y. Voronenko,
  M. Püschel, "Multiplierless Multiple Constant Multiplication", ACM Trans. Algorithms 3(2), 2007.
  N. Boullis, A. Tisserand, "Some Optimizations of Hardware Multiplication by Constant Matrices",
  IEEE Trans. Computers 54(10), 2005, which covers constant **matrices**, the case here. A trit
  matrix is the simplest constant matrix: every coefficient is a single signed digit, so the
  greedy pair (two-term subexpression) extraction applies directly.

## Results: additions

The test layers are square n x n random trit matrices. Each entry is nonzero with probability d,
and a nonzero is ±1 with equal odds. The trained models here have about 1/3 zeros
(`docs/anomaly_detection.md`: 27-33% zero trits; `phase0/train.py` logs `zero_frac`), so
**d = 2/3 is the main case**. 1/2 and 1/3 are a sweep. All the numbers below are **additions per
weight** (adds / (m·k)), and every program was checked exactly against W x.

No trained checkpoint is in this container (no `data/` or `runs/`). Trained weights may have more
shared structure than random ones, and the structured rows show what that would be worth. Run the
CLI below on a real checkpoint to find out.

| kind | n | nonzero | naive | cse | rsr (b) | rsr+cse (b) | best vs naive | lower bound | cse s | rsr+cse s |
|---|---|---|---|---|---|---|---|---|---|---|
| random | 64 | 0.67 | 0.657 | **0.278** | 0.345 (4) | 0.291 (2) | 2.37x | 0.079 | 0.01 | 0.02 |
| random | 128 | 0.67 | 0.660 | **0.254** | 0.306 (4) | 0.259 (2) | 2.60x | 0.069 | 0.04 | 0.15 |
| random | 256 | 0.67 | 0.665 | 0.229 | 0.276 (5) | **0.227** (3) | 2.93x | 0.061 | 0.43 | 0.67 |
| random | 512 | 0.67 | 0.668 | 0.208 | 0.243 (5) | **0.200** (4) | 3.35x | 0.054 | 4.5 | 6.5 |
| random | 1024 | 0.67 | 0.668 | 0.190 | 0.220 (6) | **0.177** (4) | 3.76x | 0.049 | 57 | 94 |
| random | 2048 | 0.67 | 0.666 | 0.175 | 0.195 (6) | **0.161** (4\*) | 4.15x | 0.044 | 715 | 224 |
| random | 256 | 0.50 | 0.497 | 0.201 | 0.257 (5) | 0.204 (2) | 2.48x | 0.058 | 0.26 | 0.55 |
| random | 1024 | 0.50 | 0.499 | 0.167 | 0.210 (6) | 0.166 (4) | 3.00x | 0.046 | 37 | 69 |
| random | 256 | 0.33 | 0.323 | 0.155 | 0.207 (7) | 0.159 (2) | 2.09x | 0.049 | 0.15 | 0.31 |
| random | 1024 | 0.33 | 0.329 | 0.130 | 0.177 (7) | 0.132 (2) | 2.52x | 0.039 | 19 | 40 |
| lowrank | 1024 | 0.42 | 0.424 | **0.057** | 0.149 (10) | 0.083 (2) | 7.45x | | 15 | 54 |
| blockrep | 1024 | 0.62 | 0.618 | 0.055 | 0.135 (8) | **0.054** (2) | 11.4x | | 47 | 90 |
| repeat | 1024 | 0.67 | 0.667 | **0.027** | 0.142 (10) | 0.028 (2) | 24.5x | | 34 | 46 |

\* At 2048, rsr+cse was run with b = 4 only, not the search.

More sizes (64-1024 at every density, structured at 64 / 256 / 1024):
`uv run python -m tern.wcomp sweep [--structured]`. The compile times are single-threaded on a
shared, busy machine. For rsr+cse they include trying 4 block widths. The structured kinds
(`wcomp.structured`) are:

- `lowrank`: re-ternarized products of rank-8 trit factors.
- `blockrep`: each 16-column chunk of a row is one of 32 shared chunks, up to sign.
- `repeat`: 1/8 as many distinct rows, each reused 8 times with a random sign.

What the table says:

- **The saving is a log factor, as Four-Russians predicts.** It goes from 2.4x at 64 to 3.8x at
  1024 and 4.1x at 2048. RSR's best block width grows with n (4 → 6), as the theory says (b ≈ log3 n).
- **The greedy CSE beats plain RSR at every size.** CSE alone is best up to 128, and the two tie at
  256. From 512 up, RSR tables followed by CSE (rsr+cse) is best, by 4-7%.
- **Structure is what pays.** Repeated or negated rows cost almost nothing, because a whole row's
  sum is one node. Low-rank-ish and chunk-dictionary matrices gain 7-11x. RSR alone can't exploit
  structure that spans blocks (0.13-0.15 there), but the CSE can.
- **The gap to the lower bound is ~3.6x for random matrices.** Better heuristics (adder-graph
  search, Voronenko-Püschel style) might close some of it, but at most 3.6x more. That alone could
  not change the wall-time or size verdicts below.

## Results: wall time (x86, C)

`wcomp.bench` emits the program as C, compiles it with `cc -O3 -march=native`, and times it next to
three kernels that **read the weights**. The machine is an Intel Xeon at 2.8 GHz with AVX-512
VNNI, a 32 KB L1i and a 1 MB L2 per core, on Ubuntu with gcc 13. Each time is the best of 5 trials,
single thread, in ns per input vector. The other agents' jobs were running at the same time, so
expect ±30% noise in any one cell.

- **compiled**: the emitted straight-line code, with no weight data. For batch 1 it has int8
  inputs, int32 temps in a scratch array, and functions of ~2048 statements. For batch 16 every
  statement adds a GCC vector of 16 int32 lanes, one zmm register.
- **dense int8**: a plain C loop over an int8 W (`acc += w[j] * x[j]`), auto-vectorized.
- **VNNI**: an int8 GEMV with AVX-512 VNNI. `vpdpbusd` does 64 u8 x s8 multiply-adds per
  instruction. The layout is 4 columns x 16 rows per 64-byte vector, with 4 accumulator chains.
  Batch 16 loads each weight vector once for all 16 inputs. This is what a tuned CPU kernel
  starts from. bitnet.cpp's and T-MAC's kernels go further, with 2-bit packing and lookups.
- **lut3**: the method of the repo's NEON kernel (`tern/rt.c`), in scalar C. It uses 1 index byte
  per 3 trits and builds a 27-entry table per group of 3 inputs for each x.
- **numpy**: the tern interpreter's `trit @ int8` (`tern/tensor.py`: an int64 numpy matmul,
  including casting W). It is only here for scale.

| n | method | adds | **batch 1** compiled µs | dense int8 | VNNI | lut3 | numpy | **batch 16** compiled µs | dense int8 | VNNI | lut3 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 64 | naive | 2678 | 0.46 | 0.37 | **0.03** | 0.95 | 9.9 | **0.04** | 0.49 | 0.08 | 0.17 |
| 64 | cse | 1155 | 0.37 | 0.38 | **0.04** | 0.98 | 9.9 | 0.07 | 0.24 | **0.06** | 0.18 |
| 128 | naive | 10836 | 1.98 | 1.45 | **0.13** | 3.55 | 21 | 0.23 | 1.01 | **0.19** | 0.56 |
| 128 | rsr | 5037 | 0.98 | 1.50 | **0.14** | 3.59 | 21 | 0.21 | 1.00 | 0.23 | 0.50 |
| 256 | naive | 43381 | 14.2 | 7.30 | **0.82** | 17.2 | 131 | 0.97 | 5.93 | **0.81** | 1.50 |
| 256 | cse | 15026 | 3.83 | 6.16 | **0.68** | 14.0 | 131 | 1.06 | 5.53 | **0.86** | 1.78 |
| 256 | rsr | 18153 | 3.74 | 6.35 | **0.68** | 14.0 | 131 | 0.88 | 3.86 | **0.67** | 2.64 |
| 512 | naive | 174311 | 80.6 | 28.6 | **2.56** | 59.3 | 368 | 5.09 | 20.7 | **2.92** | 6.16 |
| 512 | rsr | 63589 | 13.2 | 32.6 | **4.51** | 109 | 368 | 3.32 | 16.6 | **2.49** | 6.33 |
| 512 | rsr+cse | 52294 | 13.8 | 29.1 | **2.73** | 62.5 | 368 | 4.33 | 14.2 | **2.41** | 6.36 |
| 1024 | rsr | 231129 | 101 | 122 | **12.6** | 238 | 1179 | 35.9 | 60.5 | **9.37** | 25.1 |
| 1024 | rsr+cse | 186024 | 88.9 | 124 | **11.1** | 236 | 1179 | 31.7 | 59.8 | **9.49** | 25.5 |

Every method was timed at every size; the full table is in the bench JSON from
`python -m tern.wcomp bench`. The rows left out (cse at 128 / 512, rsr+cse at 64-256) look the
same. All the kernels agree bit for bit with the dense result in every run.

What is comparable:

- All five compute the same int32 y from the same int8 x, single-threaded, on the same machine.
- The **compiled** code reads only x. The other kernels also read W: 1 byte per weight for dense
  and VNNI, 1 byte per 3 weights for lut3. The compiled code's "weights" are its instructions
  instead. At n = 1024 that is 1.8-2.8 MB of code, more than the L2. The 1 MB of int8 weights fits
  the L2 and streams with hardware prefetch.
- The **real** baseline for this repo is the NEON table-lookup kernel and the Metal kernels on
  Apple Silicon. They can't run on this x86 box. `lut3` is its method, but scalar, so it says
  nothing about the NEON speed. **VNNI is the honest stand-in** for a tuned SIMD kernel that reads
  the weights.

What it shows:

- **Fewer additions do buy time against the naive code:** 2.4-2.7x fewer additions, 3.8-6x less time
  (naive vs rsr at 256-512, batch 1). Naive code spends more on its long instruction stream. They also buy time against the scalar kernels that read W.
- **They don't buy time against a SIMD dot product.** At batch 1 the compiled code runs at about
  2 additions per ns (rsr+cse at 1024: 186k additions in 89 µs). Each one is a scalar
  load-add-store, and a 2 MB instruction stream has to be fetched from L3. VNNI does 64 MACs per
  instruction from a prefetched data stream: 94 MACs per ns here. Even the counting lower bound
  (0.049 per weight, 51k additions at 1024) at the same speed would take ~26 µs, still 2x slower
  than VNNI.
- **Batch 16 is the compiled code's best case.** Each instruction is a 16-lane vector add, and the
  instruction stream is shared by 16 inputs. It wins at 64 x 64, ties at 128, and is ~30% slower at 256.
  It is 3.3x slower at 1024. There the temps (64 bytes each at 16 lanes) no longer fit in L1, and
  the code (2.8 MB) doesn't fit in L2. Emitting in column strips sized for L1 (`strip_cols="auto"`)
  barely helped: 1024 rsr batch 16 went from 35.9 to 31.2 µs, and the code grew to 6 MB.
- The interpreter's numpy `trit @ int8` is 10-100x slower than everything else. It was never meant
  to be fast.

## Results: size

`.text` bytes of the compiled C object (batch 1), against the weights packed at **1.6 bits / trit**
(`.t5`: 5 trits per byte, `tern/storage.py`), at 2 bits / trit, and at int8:

| n | method | adds | code KB | bytes / add | .t5 KB | 2-bit KB | int8 KB | code / .t5 |
|---|---|---|---|---|---|---|---|---|
| 64 | cse | 1155 | 20 | 17 | 0.8 | 1 | 4 | 24x |
| 256 | naive | 43381 | 463 | 10.9 | 12.8 | 16 | 64 | 36x |
| 256 | rsr | 18153 | 147 | 8.3 | 12.8 | 16 | 64 | 11x |
| 512 | naive | 174311 | 2175 | 12.8 | 51.2 | 64 | 256 | 42x |
| 512 | rsr | 63589 | 474 | 7.6 | 51.2 | 64 | 256 | 9.3x |
| 1024 | rsr | 231129 | 1917 | 8.5 | 205 | 256 | 1024 | 9.4x |
| 1024 | rsr+cse | 186024 | 1843 | 10.1 | 205 | 256 | 1024 | 9.0x |

- An x86 addition with two memory operands takes 8-12 bytes. At 0.18 additions per weight that is
  ~14 bits per weight, against 1.6.
- A compact encoding doesn't rescue it. A temp needs two operand ids and a sign, and a row term
  needs one id and a sign, each id ⌈log2(nodes)⌉ = 17 bits at 1024. That makes **4.0 bits per weight
  for rsr+cse at 1024** (4.6 for rsr). It is still 2.5x the `.t5` weights, and every bit would
  have to be decoded by an interpreter loop, which is a weight kernel again.
- More generally, the program has to encode W (most random trit matrices need log2 3 = 1.58 bits per
  weight, whatever the representation). So a program can at best tie the weights on size, and the
  weights already sit at that floor. For memory-bound inference, where bytes moved per token set
  the speed, compiled code can only lose. The one exception is weights with real structure, such
  as repeated or low-rank rows, where both the program and an entropy coder would shrink.

## Conclusion

| question | answer |
|---|---|
| Fewer operations than the weights? | **Yes.** 3.8x fewer additions than one per nonzero at 1024 (4.1x at 2048), growing like log n; 7-25x on structured matrices. The lower bound leaves ≤3.6x more for random ones. |
| Faster wall time? | **Only against naive or scalar kernels.** 8x slower than an AVX-512 VNNI GEMV at batch 1 and 3.3x at batch 16 (1024). It wins only on tiny layers at batch 16. |
| Smaller than the weights? | **No.** 9-43x the 1.6-bit packed weights as machine code, and ≥2.5x even ideally encoded. |

So the shared-subexpression structure is real and measurable, but SIMD hardware and memory
traffic set the speed of ternary inference, not addition counts. The way to cash in the
Four-Russians saving is the one the existing kernels already use: keep the weights packed as data
(1.6-2 bits per trit), and spend the arithmetic on **activation-side tables**, built once per
input and shared by all the rows. That is T-MAC, bitnet.cpp, RSR-core and this repo's NEON `TBL`
kernel. The compiled-code view adds two things. First, its op counts show the possible saving: RSR
with b ≈ log3 n tables instead of 3-trit groups is 0.22 additions per weight vs ~0.34 at 1024.
Second, the CSE results suggest that if trained layers have repeated or low-rank structure, a
weight-side preprocessing pass (RSR-style indices) could pay. Measuring that on a real checkpoint
is the next step.

## Running it on trained weights

```sh
# op counts for every 2-D trit matrix in a checkpoint (.npz from the exporters: `layers.N.*.codes`;
# .t5 containers; or one .npy), checked exactly against W x
uv run python -m tern.wcomp stats model.npz                      # all layers, all four methods
uv run python -m tern.wcomp stats model.npz --key 'layers.0.*' --methods naive,rsr,rsr+cse
uv run python -m tern.wcomp stats w.t5 --json                    # JSON lines

# time the emitted C against dense / VNNI (x86 only) / lut3 kernels on this machine
uv run python -m tern.wcomp bench model.npz --key 'layers.0.q.codes' --method rsr+cse --batch 1,16

# emit one layer as C (batch B: vector lanes) or as tern source
uv run python -m tern.wcomp emit model.npz --key 'layers.0.q.codes' --method cse -o q.c
uv run python -m tern.wcomp emit model.npz --key 'layers.0.q.codes' --method rsr -o q.tern
```

- `stats` prints additions per weight (and per nonzero) and `prog_bits_per_weight`, the compact
  program encoding from the size section. Compare that with 1.6 for `.t5` weights.
- The rows of W are the outputs: `codes` in the model `.npz` are (out, in), as `bitlinear` uses
  them. Use `--transpose` for a file stored (in, out).
- On Apple Silicon, `bench` compiles with the system clang. The VNNI column is absent there; the
  repo's own NEON kernel is the comparison to make (`matvec` in tern).
- cse on a 2048-wide layer takes minutes, and rsr+cse tries 4 block widths. `--methods naive,rsr`
  is the quick look.
- Python API: `wcomp.compile(W, "rsr+cse")` returns a `Program` (`.adds`, `.eval(X)`, `.depth()`, `.encoded_bits()`),
  with `wcomp.emit_c`, `wcomp.emit_tern`, `wcomp.bench`, and `wcomp.counting_lower_bound`.

## Tests

`uv run pytest -q tests/test_weight_compiler.py` checks:

- Every compiler, both CSE implementations, and several block widths on tiny matrices,
  exhaustively, and on random int8 vectors up to 64 x 64. That includes edge cases (zero,
  all-ones, negated rows, single row or column) and the structured kinds.
- That the emitted C, with and without strips and at batch 1 / 4, agrees with the weight kernels.
- That the emitted tern passes `tern.check` and matches `W @ x` in the interpreter.
- The CLI on `.npy`, `.t5` and a model-style `.npz`.
