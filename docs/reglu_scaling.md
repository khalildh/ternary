# How the recurrent ReGLU circuit grows

The [recurrent ReGLU toy](paper/recurrent_reglu.md) is one program of 5,908,241 gates `v = (Σ ±a) · ReLU(Σ ±b)` per
microtick, for a d128 / 4-layer / 4-head model with an 85-token vocabulary and a 160-slot cache. A reviewer asked how
it scales. This note re-lowers the whole program (`compile_graph` → `lower_arithmetic.lower` → `lower_reglu.lower`)
at 37 other shapes with random weights, counts what the lowering emits, fits each count with terms from the
construction, and extrapolates to a small real model.

**Summary.** Per microtick the circuit is dominated by **16 · L · N · D gates of K/V cache muxes**: every tick
rewrites and reads every slot of every layer's bank through one-hot selectors. Next is **3,964 · H · N gates of integer
softmax**: an exp polynomial, a rounding shift and a division circuit per (head, key). The transformer's own matrices
(16 · D² + 3.8 · F² · D) are a small share. The fitted model predicts every measured shape within 0.3 % (leave-one-out
0.4 %). Fitted on shapes up to 18.5M gates, it predicts a held-out 44.1M-gate shape within 0.12 %. Extrapolated to
d768 / L12 / H12 / a 32k vocabulary / a 2048-token cache, the circuit would have **about 495M gates per microtick**
(63 % cache muxes, 22 % softmax), **40.5 MB of typed state**, and about **1.06G padded proof rows per tick**. At the
measured prover rate that is **8.2 h per tick and 4.8 days per token** (14 ticks). That last part is an extrapolation,
not a measurement.

Code: [scripts/research_reglu_scaling/measure.py](../scripts/research_reglu_scaling/measure.py) (one lowering per
shape → `docs/results/reglu_scaling/<shape>.json`), [fit.py](../scripts/research_reglu_scaling/fit.py) (fits, checks,
extrapolation → [fit.json](results/reglu_scaling/fit.json); `fit.py tables` prints the tables below). They are Python
glue around the Python lowering and the PR #399 provenance recorders, which tern cannot import or call. One library
change: `compile_graph(..., toy_only=False)` lifts the d128 / L4 / V85 shape check
(`tests/test_recurrent_actor.py::test_other_shapes_only_with_toy_only_false`).

```sh
uv run python -m tfs.reglu_weights
uv run python scripts/research_reglu_scaling/measure.py toy                 # the trained toy: hash = the shipped program
uv run python scripts/research_reglu_scaling/measure.py values              # weight-value dependence
uv run python scripts/research_reglu_scaling/measure.py one --D 256 --N 320 # any shape (D L H N V F; default the toy's)
uv run python scripts/research_reglu_scaling/fit.py                         # fits, checks, extrapolation
```

The toy-shape inputs (actor data, arithmetic nets, the trained checkpoint) are the local PR #377–#381 build products
that `tfs/reglu_lens.py` `SOURCES` names. The clock, phase and actor nets of other shapes are exported fresh (tern,
`build/reglu_scaling/nets/`). One lowering takes 15 s and 2–4 GB at the toy, and 60 s and about 8 GB at 44M gates. Every
shape was lowered in its own process under `memguard.sh`.

## Method

- **What varies.** Width D (32–512), layers L (2–16), heads H (1–16), cache slots N (40–512), vocabulary V
  (85–1360), and the FFN code width F (4–32; the cube is F² · D). Each is varied one at a time from the toy (26
  shapes), plus 11 shapes that vary several at once. The one-at-a-time sweeps alone cannot separate N · D from N and
  D, so the joint shapes are needed.
- **What is fixed.** KVQ 4, CQ 127, one skill, serial actors of depth ≤ 2, and the actor rules. The actor rules name
  the toy's token ids, so at another vocabulary the extra ids are simply unused. **The number of actors is not a
  parameter.** The owner is one register, the depth limit is two parent registers in `region_net.tern`, and all actors
  share the N cache slots. Actors cost a constant 6,557 gates; more of them only need a larger N.
- **What was bypassed.** These shapes are sizing artifacts, not trained or tested systems. The arithmetic circuits'
  int64 domain argument was made for d0 = 128 and cache ≤ 160 (`lower_arithmetic.norm` / `codes` check d0 = 128 and
  F = 8). The script's `Builder` subclass drops those two checks and keeps the method bodies, so the gate structure is
  the same; it does not check that the numbers would stay in range. The clock and the probability division are
  bounded to N ≤ 512, so N = 2048 is beyond both.
- **L = 1 cannot be built.** The skill is injected after block 2 (`D.CUT = 1`), so L starts at 2.
- **Rows without proving.** `measure.stark_rows` replicates `wire_stark`'s plan and layout (`reglu_air.rs`).
  Constant reads are folded; a wire read by both forms counts once; a gate takes ⌈(terms + 1) / 2⌉ rows (at least 1);
  segments are greedy 2^20-row blocks; every dynamic G gets a range row, and so does every state input. The L-sum and
  output range checks come from calibration on real runs, so they are taken as the toy's share of the gates (13.8 %).
  **Validated on the toy against the measured layout** ([wire_stark.md](wire_stark.md), "Per-tick proofs"):
  6,107,887 gate rows against 6,107,882 measured (the 5 extra rows are the 3 gates that feed only observers, which the
  prover's cone drops), 2,022,112 dynamic-G checks against 2,022,111, and **10,223,616 padded rows, exactly**. No
  proof was run.

## Do weights change the count?

Weights only fill constant cells. The lowering folds a product to a constant wire when one factor is a known 0, and
it shares a product per (wire, distinct constant), so values can matter a little. On the toy shape:

| weights | gates | edges | wires | levels |
|---|---:|---:|---:|---:|
| trained checkpoint | 5,908,241 | 15,593,046 | 6,091,150 | 12,414 |
| random, seed 3 | 5,914,489 (+0.11 %) | 15,607,559 | 6,099,475 | 12,414 |
| random, seed 4 | 5,914,394 | 15,607,296 | 6,099,450 | 12,414 |
| random, 50 % of int16 entries zeroed | 5,885,319 (−0.39 %) | 15,526,739 | 6,067,666 | 12,414 |
| all zero | 3,133,123 | 8,173,766 | 3,303,883 | 2,175 |

The count is nearly value-independent, for a structural reason. The four blocks share gates, and a block's weights
are **selected by the phase one-hot each tick** (`weight = layer_onehot @ stack(W_0..W_L-1)`). So the QKV / O / FFN
matrices are changing wires, not constants: every product is a full product of two changing values (3 gates), and
only a weight that is zero in all L layers folds away. Constant tables fold more: the embedding and unembedding read
`E` directly. All-zero weights fold half the program and collapse its depth, because everything downstream of the
residual becomes constant. The measured shapes use random weights (seed 3); trained weights would differ by about
0.1 %.

## Measurements (one dimension at a time; the rest at the toy's values)

Every number per microtick. "State raw" is the int64 feedback vector (8 B per value); "typed" is the state's own
dtypes (int8 / int32 cache, int64 registers). Padded rows are per tick in the STARK layout above.

| D | gates | edges | wires | levels | state typed (B) | state raw (B) | constants | gate rows | padded rows |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 3,495,391 | 9,126,338 | 3,547,712 | 12,384 | 71,184 | 378,384 | 5,023 | 3,531,392 | 6,160,384 |
| 64 | 4,269,927 | 11,182,499 | 4,366,908 | 12,399 | 112,656 | 706,576 | 8,659 | 4,348,285 | 7,077,888 |
| 128 | 5,914,489 | 15,607,559 | 6,099,475 | 12,414 | 195,600 | 1,362,960 | 14,616 | 6,114,389 | 10,223,616 |
| 256 | 9,592,200 | 25,725,008 | 9,950,028 | 12,429 | 361,488 | 2,675,728 | 23,362 | 10,182,567 | 17,039,360 |
| 512 | 18,513,453 | 51,055,445 | 19,212,493 | 12,444 | 693,264 | 5,301,264 | 36,382 | 20,474,277 | 33,947,648 |

| L | gates | edges | wires | levels | state typed (B) | state raw (B) | constants | gate rows | padded rows |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 5,232,804 | 13,667,034 | 5,331,508 | 12,414 | 103,440 | 687,120 | 12,814 | 5,313,801 | 8,519,680 |
| 3 | 5,573,658 | 14,637,324 | 5,715,507 | 12,414 | 149,520 | 1,025,040 | 13,719 | 5,771,626 | 9,961,472 |
| 4 | 5,914,489 | 15,607,559 | 6,099,475 | 12,414 | 195,600 | 1,362,960 | 14,616 | 6,114,389 | 10,223,616 |
| 6 | 6,596,157 | 17,548,041 | 6,867,417 | 12,414 | 287,760 | 2,038,800 | 16,410 | 6,914,949 | 11,796,480 |
| 8 | 7,277,827 | 19,488,526 | 7,635,360 | 12,414 | 379,920 | 2,714,640 | 18,203 | 7,715,497 | 13,369,344 |
| 12 | 8,641,166 | 23,369,498 | 9,171,174 | 12,414 | 564,240 | 4,066,320 | 21,718 | 9,316,461 | 15,990,784 |
| 16 | 10,004,505 | 27,250,480 | 10,706,959 | 12,414 | 748,560 | 5,418,000 | 25,204 | 10,917,380 | 19,660,800 |

| H | gates | edges | wires | levels | state typed (B) | state raw (B) | constants | gate rows | padded rows |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3,998,012 | 10,637,612 | 4,185,180 | 12,426 | 180,240 | 1,332,240 | 20,638 | 4,211,403 | 7,241,728 |
| 2 | 4,625,189 | 12,258,651 | 4,809,826 | 12,420 | 185,360 | 1,342,480 | 16,827 | 4,829,027 | 8,650,752 |
| 4 | 5,914,489 | 15,607,559 | 6,099,475 | 12,414 | 195,600 | 1,362,960 | 14,616 | 6,114,389 | 10,223,616 |
| 8 | 8,510,997 | 22,359,795 | 8,699,694 | 12,408 | 216,080 | 1,403,920 | 13,207 | 8,710,605 | 13,893,632 |
| 16 | 13,712,921 | 35,891,129 | 13,911,069 | 12,402 | 257,040 | 1,485,840 | 12,418 | 13,915,737 | 21,233,664 |

| N | gates | edges | wires | levels | state typed (B) | state raw (B) | constants | gate rows | padded rows |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 40 | 2,844,467 | 7,627,719 | 2,899,547 | 12,408 | 51,600 | 343,440 | 12,150 | 2,990,247 | 5,111,808 |
| 80 | 3,867,751 | 10,287,495 | 3,966,134 | 12,411 | 99,600 | 683,280 | 12,973 | 4,031,571 | 6,815,744 |
| 160 | 5,914,489 | 15,607,559 | 6,099,475 | 12,414 | 195,600 | 1,362,960 | 14,616 | 6,114,389 | 10,223,616 |
| 320 | 10,008,505 | 26,249,311 | 10,366,420 | 12,417 | 387,600 | 2,722,320 | 17,625 | 10,280,565 | 17,039,360 |
| 512 | 14,921,465 | 39,019,829 | 15,486,426 | 12,417 | 618,000 | 4,353,552 | 20,767 | 15,280,115 | 25,952,256 |

| V | gates | edges | wires | levels | state typed (B) | state raw (B) | constants | gate rows | padded rows |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 85 | 5,914,489 | 15,607,559 | 6,099,475 | 12,414 | 195,600 | 1,362,960 | 14,616 | 6,114,389 | 10,223,616 |
| 170 | 6,014,100 | 15,882,771 | 6,205,357 | 12,414 | 196,280 | 1,363,640 | 20,802 | 6,224,790 | 10,223,616 |
| 340 | 6,206,596 | 16,417,460 | 6,409,354 | 12,414 | 197,640 | 1,365,000 | 32,133 | 6,438,913 | 10,485,760 |
| 680 | 6,581,464 | 17,463,356 | 6,801,707 | 12,414 | 200,360 | 1,367,720 | 49,278 | 6,857,024 | 11,403,264 |
| 1360 | 7,321,399 | 19,531,935 | 7,562,926 | 12,414 | 205,800 | 1,373,160 | 69,882 | 7,683,373 | 12,320,768 |

| F | gates | edges | wires | levels | state typed (B) | state raw (B) | constants | gate rows | padded rows |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 5,877,334 | 15,492,454 | 6,062,295 | 12,414 | 195,600 | 1,362,960 | 14,591 | 6,066,478 | 10,223,616 |
| 8 | 5,914,489 | 15,607,559 | 6,099,475 | 12,414 | 195,600 | 1,362,960 | 14,616 | 6,114,389 | 10,223,616 |
| 16 | 6,038,146 | 15,997,963 | 6,223,205 | 12,414 | 195,600 | 1,362,960 | 14,689 | 6,277,969 | 10,223,616 |
| 32 | 6,483,202 | 17,420,394 | 6,668,385 | 12,414 | 195,600 | 1,362,960 | 14,813 | 6,876,575 | 11,534,336 |

Joint shapes (several dimensions at once; the fit needs them):

| D | L | H | N | V | F | gates | edges | levels | state typed (B) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 2 | 2 | 80 | 170 | 4 | 1,836,699 | 4,811,447 | 12,402 | 30,136 |
| 32 | 6 | 1 | 320 | 170 | 8 | 3,036,020 | 7,970,851 | 12,399 | 156,344 |
| 128 | 8 | 8 | 40 | 680 | 16 | 4,660,323 | 12,958,891 | 12,402 | 112,680 |
| 256 | 2 | 8 | 40 | 85 | 8 | 5,727,532 | 15,119,935 | 12,417 | 53,648 |
| 256 | 3 | 2 | 80 | 340 | 4 | 6,078,355 | 16,398,194 | 12,432 | 138,248 |
| 64 | 8 | 4 | 320 | 340 | 16 | 9,365,839 | 24,668,746 | 12,402 | 429,576 |
| 64 | 4 | 16 | 160 | 85 | 32 | 12,383,537 | 32,453,838 | 12,387 | 174,096 |
| 512 | 2 | 8 | 80 | 170 | 8 | 14,324,579 | 38,051,506 | 12,435 | 188,344 |
| 32 | 2 | 8 | 512 | 85 | 16 | 17,701,647 | 46,071,320 | 12,381 | 157,712 |
| 256 | 6 | 4 | 320 | 170 | 8 | 17,956,900 | 48,117,916 | 12,432 | 1,066,168 |
| 512 | 8 | 8 | 320 | 680 | 16 | 44,107,291 | 123,400,695 | 12,441 | 2,815,144 |

**Layers, predicted before measuring.** The blocks share gates, and the phase one-hot picks each block's weights and
cache bank. So the prediction was: the block circuit is fixed in L, and L adds only its K/V bank, i.e. the cache-write
mux and the bank-select read for N · D more K and V elements (about 16 · N · D = 327,680 gates per layer at the toy,
plus 16 · N · H for the int32 scales), and the L-way weight select (a few hundred gates per layer, since the select
sums already exist). Measured: **+340,834 gates per layer**, exactly linear from L = 2 to 16 (8,641,166 − 5,914,489 =
8 × 340,834 at L = 12). Levels do not change with L. Per token the cost is (L + 2) ticks × this, so the cache term
grows as L² per token.

**Levels are flat:** 12,381–12,444 at every shape. A reduction (a matmul row, a cache read) is one gate of unbounded
fan-in, so width, cache and vocabulary add only edges. The depth comes from the bit-serial arithmetic circuits: 62-step
shift and division chains through the norms, quantizers and softmax. Only the max tournaments add log₂ N or log₂ V
levels.

## Fits, explained from the construction

Each group of source ops (the PR #399 provenance labels: `tfs/reglu_lens.py` `COMPONENTS`) is fitted separately, with
the monomials its construction predicts. Totals are the sum of the groups. Largest relative error over the 37 random
shapes: gates 0.29 %, edges 0.13 %, gate rows 0.9 %, dynamic-G checks 0.04 %. Leave-one-out: gates 0.40 %, edges
0.20 %, gate rows 4.2 %. **Held out entirely** (fitted only on shapes ≤ 18.5M gates), the 44.1M-gate shape (D512 L8 H8
N320 V680 F16) is predicted at −0.12 % gates, −0.003 % edges, −0.6 % gate rows. Typed state is exact.

| group (toy gates) | fitted gates per microtick (leading terms) | where the terms come from |
|---|---|---|
| attention over the cache (2.74M) | **3,964 H N** + 6 N D + 13 N + 649 H + 556 D, exact to rounding | per (head, key): the integer softmax, 3,526 gates (exp polynomial, a variable rounding shift, the `small16` probability division; 2,256,676 at the toy), plus the score's 23-bit rounding shift and mask (435). 6 N D: q·k and p·v as products of two changing values (3 gates each) |
| K/V cache writes and reads (1.52M) | **16.0 L N D** + 16.4 L N H + 942 D + … | each tick the cache-write mux `old + enable·(new − old)` (5 gates per element: sub, 3-gate product, add) runs over **every slot of every layer**, for K and V; the read `einsum('l,lnhd->nhd')` selects the bank with the layer one-hot (3 gates per element, K and V). 16 = 2 × (5 + 3). The H term is the same for the int32 scales |
| dense layers (1.53M) | **16.0 D²** + 3.8 F² D + 8,982 D + 2.3 N D/H + … | QKV + O: 4 D² products of a selected weight with a changing input, 3 gates each since the weights are phase-selected (12 D²), plus 4 D² selection sums. Cube: F² D products (3 gates each) and their selection sums, ≈ 4 F² D. 8,982 D: the per-element norm / quantizer divisions and the per-output rounding shifts and clips (the bit-serial part). N D/H: the RoPE tables selected by position one-hot |
| vocabulary (0.12M) | **979 V** + 0.87 V·min(D,255) + 0.67 D·min(V,255) + … | per logit, the unembedding's rounding shift and clip and the argmax tournament. Products with the constant tables `E` are shared per (wire, distinct int8 value) and saturate at 255 values. Edges grow as V D (each logit's sum reads D codes) |
| other compiled (6,557) | 30 N + 5 V + 8 L + D + 1,172 | actor controller, phase net, skill, state latches: constant apart from addressing |

Edges follow the same terms (attention 10,310 H N + 16 N D; cache 42 L N D; vocabulary 2,578 V + 2.6 V D), and so do
proof rows. **State bytes, exact:** typed = 2 L N D (int8 K, V levels) + 8 L N H (int32 scales) + 48 N (six int64
token / owner / position / mask memories) + 8 V (logits) + 16 D + 872. Raw = 8 × (2 L N D + 2 L N H + 6 N + V + 2 D +
109).

## Extrapolation (not measured)

Assumptions: the fitted formulas hold beyond the measured range (D ≤ 512, N ≤ 512, V ≤ 1360, F ≤ 32). The lowering
is unchanged: one program per microtick, all phases in it, L + 2 = 14 ticks per token. The int64 arithmetic domain is
assumed to hold, although it was argued only for the toy: N = 2048 needs a wider probability division than `small16`,
so the softmax term is if anything an underestimate. The proof cost is the toy's measured rate, 284 s per 10,223,616
padded rows on this M4 Pro with 6 threads, scaled linearly in padded rows. Segments are a fixed 2^20 rows, so the
prover's per-segment work and memory stay the same and the total grows with the number of segments. The proof is 5.0
MB per 12 segments, scaled the same way. The L-sum and output checks are taken at the toy's 13.8 % of gates.

| | toy (fit / measured) | small real: d768 L12 H12 N2048 V32768 F80 | same with F8 |
|---|---:|---:|---:|
| gates per microtick | 5.91M / 5,908,241 | **495M** | 475M |
| — K/V cache muxes | 1.52M | 311M (63 %) | 311M |
| — attention over the cache (softmax) | 2.74M | 107M (22 %) | 107M |
| — vocabulary | 0.12M | 40M (8 %) | 40M |
| — dense layers | 1.53M | 37M (7 %) | 17M |
| nonzero edges | 15.6M | 1.42G | 1.32G |
| wires | 6.10M | 535M | 515M |
| levels | 12,414 | ≈ 12.5k (flat) | ≈ 12.5k |
| state, typed | 195,600 B | **40.5 MB** | 40.5 MB |
| state, raw int64 | 1.36 MB | 307 MB | 307 MB |
| proof rows per tick (gate + range) | 9.1M | 923M | 840M |
| padded rows per tick | 10,223,616 | 1.06G (884 segments) | 0.98G |
| prove one tick | 284 s (measured) | **29,400 s ≈ 8.2 h** | 7.5 h |
| prove one token (L + 2 ticks) | 28 min | **4.8 days** | 4.4 days |
| proof size per tick | 5.0 MB (measured) | ≈ 370 MB | ≈ 340 MB |

`fit.json` `targets` has the toy check: the fit reproduces the toy's 10,223,616 padded rows, 284 s, and 5.0 MB per
tick.

## What dominates, and what would change it

As the model grows, the **cache term 16 · L · N · D** dominates. It is the bounded-mux design of PR #379: the cache is
a register file, and every microtick is a full, fixed circuit, so each tick writes through a mux at every (layer, slot,
element) and reads every layer's bank through the layer one-hot. A real design would keep the cache in **addressed
memory, proved with a memory-checking argument**: the offline memory checking or LogUp-style RAM of zkVMs, which
`wire_stark`'s LogUp already has the machinery for. Then a tick pays for its accesses, not for the capacity: D writes
per token, and one layer's N · D reads per block. That removes the factor L and the 5-gate write mux, roughly 300M →
a few million memory rows at the small-real shape. This estimate comes from counting accesses; it was not measured.

The next term is the **softmax, ≈ 4,000 gates per (head, key)**. Exp, the rounding shift and the probability division
are bit-serial circuits over 63-bit integers. A lookup argument (exp and reciprocal tables, limb range checks, as
`wire_stark` already does for its range rows) would replace most of each with a few rows. After both changes, the
**dense layers (16 D² + 3.8 F² D) and the vocabulary (≈ 1,000 V per logit, V D edges)** would dominate. Those are what
any per-token proof of a transformer pays. The vocabulary head runs in every microtick although only the finish phase
uses it: per-phase programs, or selector-gated segments the prover can skip, would make it once per token. Since all
phases are one program today, every per-tick cost is paid L + 2 times per token.

## Limits

- Random weights, one seed per shape (the count moves by 0.1 % between seeds and the trained checkpoint). Nothing
  here was run as a system apart from the toy.
- The arithmetic bounds (d0, F, N ≤ 512, the int64 domain) were bypassed or exceeded for counting only.
- Proof rows are a static model validated on one program (the toy): its L / output checks are taken at the toy's
  share, and prover time is assumed linear in padded rows. No proof was run for this note.
- The extrapolation goes beyond the largest measured value by 1.5× (D), 4× (N) and 24× (V). It assumes the per-group polynomials
  stay exact there. They were exact to within 0.3 % over the measured range, including a 2.4× held-out jump in gates.
