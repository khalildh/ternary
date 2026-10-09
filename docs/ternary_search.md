# Ternary vector search on real sentence embeddings

How well does nearest-neighbour search with ternary codes ({−1, 0, +1} per dimension, packed as
`tvec` bit planes) work compared with float32, int8 and 1-bit binary codes: recall, memory, speed?

**Short answer.** On 100k MiniLM sentence embeddings, exact ternary search finds 73% of the
true top-10 (binary: 61%), at 2 bits per dimension (binary: 1). Used as a first stage, a ternary
top-100 re-ranked in float32 gets **99.8%** recall@10, and 99.99% when the query stays int8
(asymmetric search). Binary needs a 3-4x longer shortlist to match that. Two other 2-bit codes
(768-bit SimHash and a 4-level scalar quantizer) come close to ternary, though, and a binary scan
costs about a third as much per vector, so ternary wins on recall per stored bit and on shortlist
length, not on raw speed. In tern, the `tvec_dot` scan runs at 2,000 queries/s on one thread
and 15,000 queries/s with 10 tasks over 100k vectors, against 440 queries/s for numpy float32
brute force.

## Setup

- **Embeddings.** `sentence-transformers/all-MiniLM-L6-v2` (384 dims, mean pooling, unit
  length), run in MLX from the local Hugging Face cache by `scripts/trit_search.py` (an MLX port
  of the BERT forward pass; it reproduces the model card's similarity example to 4 digits). The
  text is 101,000 unique TinyStories sentences of 5-40 words (`data/TinyStoriesV2-GPT4-train.txt`,
  in file order). From these, 1,000 random sentences are held out as queries, leaving **100,000
  vectors** in the corpus. Embedding took 32 s on the GPU.
- **Ground truth.** Exact float32 cosine (= dot product) top-10, computed with numpy.
  **recall@10** is |found top-10 ∩ true top-10| / 10, averaged over the 1,000 queries.
- **Ternary codes.** For each vector, t = k · mean|v|, then v > t → +1, v < −t → −1, otherwise 0.
  Variants:
  - *scaled*: the score is multiplied by a per-vector scale s = mean of |v| over the non-zero
    trits, which approximates v ≈ s · c;
  - *centered*: the corpus mean is subtracted before quantizing;
  - *asymmetric*: the corpus is ternary but the query is not (float32 or int8).
- **Baselines** (numpy, same machine):
  - float32 brute force;
  - int8 with a per-vector scale (round(127 v / max|v|));
  - binary sign codes ranked by Hamming distance, also with corpus-mean centering;
  - two codes with ternary's 2 bits per dimension: SimHash (signs of 768 random projections) and
    a 4-level scalar quantizer.
- **Re-ranking.** A shortlist of the L best candidates by the cheap code is re-scored exactly in
  float32 (numpy) or int8 (tern, `idot`), and the top-10 of the shortlist is returned.

Reproduce (data goes to `data/trit_search/`, which is git-ignored):

```sh
uv run python scripts/trit_search.py embed      # 101k sentences -> corpus.npy / queries.npy (~1 min)
uv run python scripts/trit_search.py recall     # threshold sweep + baselines (~5 min)
uv run python scripts/trit_search.py curve      # recall vs shortlist length
uv run python scripts/trit_search.py bench      # numpy queries/s, 1 and 10 threads
uv run python scripts/trit_search.py export --k 0.7
uv run python -m tern.compiler examples/trit_search.tern
examples/trit_search data/trit_search k0.7 384 10 bench
clang -O3 -mcpu=apple-m1 -DDIM=384 examples/algorithms/dot_bench.c -o /tmp/dot_bench && /tmp/dot_bench
```

`examples/trit_search.tern` checks every id it returns (single-thread, tasks, `parallel for`,
`matmul`) against the numpy computation of the same ranking. Ties go to the lower id, or to the
earlier shortlist position when re-ranking. On the full data there were 0 differing ids out of
40,000. `tests/test_trit_search.py` runs the same check on a small synthetic corpus, interpreted
and compiled.

## Results

Apple M4 Pro (10 performance + 4 efficiency cores), shared with MLX training and other agents.
The load average was 13 during the tern runs, 10 during the C and numpy runs, and 30-50 earlier
in the session. Under load the same tern run measured 6x slower, so treat the speeds as rough
ratios. Each figure is the best of 3 runs over 1,000 queries (numpy: 200 queries), including
top-k selection unless marked "scan only". Memory is for the 100k-vector corpus.

| method | bits/dim | memory | recall@10 | queries/s, 1 thread | queries/s, multi-thread |
|---|---|---|---|---|---|
| float32 brute force (numpy matvec) | 32 | 153.6 MB | 1.000 | 439 | 534 (Accelerate, 10 threads) |
| float32, batch of 200 queries (numpy matmul) | 32 | 153.6 MB | 1.000 | 1,273 | 1,193 |
| float32 NEON fma (C, scan only) | 32 | 153.6 MB | 1.000 | 335 | – |
| int8, per-vector scale (numpy, scored in f32) | 8 | 38.4 MB | 0.994 | 435 | 503 |
| int8 NEON `sdot` (C, scan only) | 8 | 38.4 MB | 0.994 | 2,038 | – |
| binary sign, Hamming (numpy `bitwise_count`) | 1 | 4.8 MB | 0.608 | 587 | (numpy is single-threaded) |
| binary, centered | 1 | 4.8 MB | 0.631 | – | – |
| binary Hamming NEON (C, scan only) | 1 | 4.8 MB | 0.608 | 11,250 | – |
| binary top-100 + float re-rank | 1 | 4.8 MB | 0.974 | – | – |
| binary, centered, top-100 + float re-rank | 1 | 4.8 MB | 0.981 | – | – |
| SimHash 768 bits | 2 | 9.6 MB | 0.678 | – | – |
| 2-bit scalar (4 levels) | 2 | 9.6 MB | 0.692 | – | – |
| **ternary k=0.7, tern `tvec_dot` scan** | 2 (1.58) | 9.6 MB | **0.729** | **2,005** | **15,200** (10 tasks); 3,196 (`parallel for` per query) |
| ternary 4-popcount NEON (C, scan only) | 2 | 9.6 MB | 0.729 | 3,577 | – |
| ternary, numpy popcount | 2 | 9.6 MB | 0.729 | 222 | – |
| ternary, per-vector scale (numpy) | 2 + 32/vector | 10.0 MB | 0.743 | – | – |
| **ternary top-100 + int8 re-rank, tern** | 2 + 8 | 9.6 + 38.4 MB | **0.992** | **1,281** | **10,188** (10 tasks) |
| ternary top-100 + float re-rank (numpy) | 2 + 32 | 9.6 + 153.6 MB | 0.998 | – | – |
| ternary corpus, int8 query, tern `matvec` | 2 | 9.6 MB | 0.789 | 1,080 | 1,291 (multicore `matvec`) |
| the same + top-100 int8 re-rank, tern | 2 + 8 | 9.6 + 38.4 MB | 0.993 | 1,080 | 1,476 (`matmul_cpu`, 50 queries per call) |
| the same + top-100 float re-rank (numpy) | 2 + 32 | 9.6 + 153.6 MB | **0.9999** | – | – |

Notes on the table:

- **Ternary memory.** 96 bytes per vector is two 384-bit planes, the layout the popcount kernel
  needs. The information content is log2(3) = 1.58 bits per trit, so 5 trits per byte would
  store a vector in 77 bytes. Inside tern a `tvec` adds a 32-byte header plus a list slot, about
  13.6 MB in total.
- **Re-rank memory.** The re-rank rows count the int8 or float vectors, which must be reachable
  (in RAM, or fetched from disk for the 100 candidates only). tern has no int8 array type, so the
  example holds the int8 codes in an `ints` (8 bytes per element, 307 MB). That is a limitation
  of the example, not of the method.
- **Thread settings.** Single-thread tern rows come from a run with `TERN_THREADS=1`, which
  affects only `matvec` / `matmul`; tasks and `parallel for` always use their own threads. With
  the default thread count, the `tvec_dot` rows were within 15% of these and `matvec` was 1,291
  queries/s.
- **Other single-thread numbers.** The int8 re-rank of 100 candidates alone runs at 21,800
  queries/s. The ternary top-100 scan without re-ranking runs at 1,597 queries/s; it is slower
  than top-10 only because insertion into a 100-long list costs more.
- **C kernels.** "C" rows are `examples/algorithms/dot_bench.c` at `-DDIM=384` on random data:
  one query, scores only, no top-k. They show what each code costs per vector: ternary 2.80 ns,
  binary 0.89 ns, int8 4.91 ns, float32 29.9 ns.

### Threshold sweep (k in t = k · mean|v|)

Recall@10, exact ternary search unless the column says otherwise. "+ float re-rank" re-ranks the
ternary top-100 in float32.

| k | zero trits | ternary query | scaled | float query (asymmetric, scaled) | + float re-rank | centered | centered + float re-rank |
|---|---|---|---|---|---|---|---|
| 0.3 | 19% | 0.703 | 0.699 | 0.762 | 0.9947 | 0.700 | 0.9948 |
| 0.5 | 31% | 0.725 | 0.731 | 0.790 | 0.9980 | 0.728 | 0.9984 |
| **0.7** | 43% | **0.729** | **0.743** | **0.802** | **0.9982** | **0.738** | **0.9985** |
| 0.85 | 50% | 0.715 | 0.729 | 0.798 | 0.9979 | 0.727 | 0.9986 |
| 1.0 | 58% | 0.698 | 0.715 | 0.787 | 0.9956 | 0.710 | 0.9979 |

The optimum is broad, at k ≈ 0.5-0.85 with about 40% zeros, the same threshold commonly used
for ternary weights. The per-vector scale is worth about +1.5 points. Centering helps the
unscaled codes slightly (+0.9 points at k = 0.7) but hurts the scaled and asymmetric variants
(0.66 and 0.69 at k = 0.7): after centering, the dot product no longer ranks like the original
cosine, and the per-vector term the scale should preserve is gone. An int8 query against the
ternary corpus (`matvec`, unscaled) gets 0.789. The full-precision side carries most of the gain
of asymmetric search.

### Recall after float re-ranking vs. shortlist length L

| code | bits/dim | L = 10 (no re-rank) | 20 | 50 | 100 | 200 | 500 | 1000 |
|---|---|---|---|---|---|---|---|---|
| binary (sign) | 1 | 0.608 | 0.797 | 0.927 | 0.974 | 0.993 | 0.9994 | 0.9999 |
| binary, centered | 1 | 0.631 | 0.810 | 0.945 | 0.981 | 0.995 | 0.9994 | 0.9999 |
| SimHash 768 bits | 2 | 0.678 | 0.860 | 0.967 | 0.989 | 0.998 | 0.9998 | 1.0 |
| 2-bit scalar (4 levels) | 2 | 0.692 | 0.888 | 0.981 | 0.997 | 0.9998 | 1.0 | 1.0 |
| **ternary k=0.7** | 2 (1.58) | **0.729** | **0.913** | **0.988** | **0.998** | **0.9999** | 1.0 | 1.0 |

## Conclusions

**Is ternary meaningfully better than binary at a modest memory cost?** For recall, yes.

- **Recall.** At 2x binary's memory (1.58 bits of information per dimension), exact ternary
  search finds 73% of the true top-10 against 61% for binary (63% centered).
- **Shortlist length.** For 99% recall after float re-ranking, ternary needs a shortlist of
  about 50; centered binary needs about 150 and plain binary about 200. For 99.8%, ternary needs
  100 and binary about 400.
- **Equal-memory codes.** Ternary is also the best of the three codes that use 2 bits per
  dimension, but the margin is small: 2-bit scalar quantization is within 1-4 points everywhere,
  and SimHash with 768 bits within 1-5. Most of ternary's gain over binary comes from spending
  twice the bits. Some comes from the zero trit itself: small components drop out instead of
  being forced to ±1, and ternary beats the other 2-bit codes at every shortlist length.

**Speed.** Ternary costs more per vector than binary.

- **Kernel cost.** The ternary kernel does 4 popcounts over 2 planes, binary 1 popcount over 1
  plane. In C that is 2.8 vs 0.9 ns per 384-dim vector, so a binary scan of 100k vectors takes
  ~90 µs and a ternary scan ~280 µs.
- **Binary with a longer shortlist.** When the full-precision vectors are in RAM, re-ranking
  is cheap. Binary plus a 3-4x longer shortlist is then the faster way to a given recall: a
  binary scan plus 400 re-ranks costs less than a ternary scan plus 100.
- **Where ternary pays off.** Its shorter shortlist matters when re-ranking is expensive: the
  vectors are on SSD or another machine, or the re-ranker is a cross-encoder rather than a dot
  product. Ternary is also a better *final* answer when there is no re-ranking at all.
- **Against float32.** Both codes are far cheaper than float: ternary scans 10x faster than a
  float32 NEON scan and uses 16x less memory.

**How close does it get to float with re-ranking?** Very close.

- A ternary top-100 (0.1% of the corpus) re-ranked with float32 gets 0.998 recall@10. With a
  top-200 shortlist it gets 0.9999.
- Asymmetric search (int8 query, ternary corpus) with a float re-rank of 100 candidates gets
  0.9999.
- The tern program re-ranks with int8 and reaches 0.992-0.993. That is int8's own ceiling
  (0.994): the shortlist contains the true neighbours, and the int8 re-ranker then confuses near
  ties.

**tern specifics.**

- **Single thread.** The compiled `tvec_dot` scan with top-10 selection takes 0.50 ms per query
  over 100k vectors, against 0.28 ms for the bare C kernel without top-k. The rest is the loop,
  list indexing and selection.
- **Tasks.** Splitting the queries over 10 tasks scales 7.6x: `tvec`s are immutable, so the
  tasks share the corpus without copying it.
- **`parallel for`.** Splitting one query's scan over the cores helps less (1.6x), because the
  top-k pass that follows is sequential.
- **`matvec` / `matmul`.** The BitLinear kernels serve as an asymmetric search kernel unchanged
  (`trits` corpus × int8 query) and are bit-exact against numpy. Their multicore speedup is small
  here, because the 100k-score top-k pass in tern dominates.

**Caveats.**

- TinyStories sentences are a narrow domain, with many near-duplicates. Recall numbers on a
  broader corpus will differ, though the ordering of methods is the usual one in the literature.
- Speeds come from a loaded shared machine (load 10-13 here, 30-50 at other times in the
  session).
- numpy's binary and ternary popcount scans are dominated by temporaries. The C rows are the fair
  comparison of the kernels.
