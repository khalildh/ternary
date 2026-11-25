# Latent Sparse Attention on the integer hybrid

Kubicek, Caciolai, Peng et al. 2026 (Prefrontal AI / ETH, arXiv 2610.42147,
github.com/Prefrontal-AI/latent-sparse-attention): each query reads only some of the keys. The keys are
projected to a small index space and grouped into buckets by Ward clustering. A query scores the bucket centroids
and reads the best buckets' keys, plus a sink and a recent window. Here that selection is put into the trained
114M integer hybrid (`loveofdoing/tern-int-hybrid-114m-mix`, `pile5/step_14783`: d768, L12, H8, YaRN to 4096) as a
key mask on its own integer attention, training-free, and measured against full attention.

Script: `scripts/research_lsa/lsa_hybrid.py` (numpy; its docstring lists the arms). Tests:
`tests/test_lsa_hybrid.py`.

## Setup

- **Model:** the forward of `lens/patching.py` HybridRef, with full attention bit-exact against it. Attention is
  the model's own integer scores, iexp and Q15 probabilities over the selected keys only. Every arm is an exact
  integer forward, and nothing else changes.
- **Selection:** the repo's flat design, ported from `src/lsa/core/reference.py` / `ward.py`. On random keys the
  port picks the same keys as the torch reference: 3 trials, 0 differing rows.
  - Settings: sink 4, window 256, pool 4, bucket 8 (cap 16), `top_k` 256, `top_p` 64.
  - The index map is training-free: each layer's top 64 principal directions of its keys, fitted on one
    calibration book (PG-19 "Dragon's Blood"), with queries through the same map.
  - The key list is shared by the layer's 8 heads (`query_heads=all`).
- **Data:** 3 other PG-19 test books (`emozilla/pg19-test`), 4096 tokens from the middle of each. Scored on
  positions 1024-4095, where the budget (516 keys) is smaller than the context.
- **Metrics:**
  - ΔNLL: the change in next-token loss against full attention, in nats.
  - top-1: agreement with full attention's argmax token.
  - recall: the share of full attention's probability mass that falls on the selected keys, averaged over layers
    and heads.

## Results

Full attention's NLL is 4.069 / 4.505 / 3.721 on the three books. The table gives means over the 3 books.

| arm | keys read | ΔNLL | top-1 | recall |
|---|---|---|---|---|
| window (sink + 256) | 260 | +0.127 | 0.786 | 0.537 |
| window_eq (sink + 512) | 516 | +0.071 | 0.832 | 0.650 |
| block: position buckets of 8, same PCA scoring | 516 | +0.037 | 0.855 | 0.698 |
| lsa: Ward, PCA of post-RoPE keys | 516 | +0.032 | 0.854 | 0.700 |
| lsa_pre: Ward, PCA of pre-RoPE q / k | 516 | **+0.021** | 0.859 | 0.675 |
| oracle: exact top 256 by summed head score | 516 | +0.001 | 0.876 | 0.738 |

Per book, ΔNLL:

| arm | Morocco | Theophrastus | Merriwell |
|---|---|---|---|
| window | +0.134 | +0.049 | +0.198 |
| window_eq | +0.067 | +0.030 | +0.117 |
| block | +0.044 | +0.013 | +0.054 |
| lsa | +0.037 | +0.011 | +0.049 |
| lsa_pre | +0.018 | +0.008 | +0.038 |
| oracle | +0.006 | −0.002 | −0.001 |

- **Training-free LSA works on this model.** At the same key count it cuts the loss of a longer window by
  2-3.5×, and cuts the loss of a plain window by 4-6×. The ordering is the same on every book.
- **The index space carries most of the gain.** Buckets of 8 consecutive keys, scored in the same PCA space,
  come within 0.005 nats of Ward. Pre-RoPE keys and queries are better again, although their recall is lower:
  they pick keys that matter more to the loss, not more of the probability mass.
- **A perfect selector would be nearly free.** The exact top 256 keys lose 0.001 nats. The remaining loss
  (+0.02-0.03) comes from the index map's ranking errors, so a trained map (the paper's non-training-free LSA) has
  room to improve.
- **Layer 0 is the weak spot.** Its recall is about 0.26 even for the oracle (a window keeps 0.12): its
  attention is spread too flat for any 516-key budget.

## Speed

These runs measure quality, not speed. The numpy script computes every score and then masks, so LSA runs
are slower than full attention (about 420 s against 280 s per book).

For the GPU decoder, `docs/integer_hybrid.md` (decode speed tables) gives the bounds:
- **Generation:** it slows only ~13 % from 2k to 4k positions (~505 → 442 tok/s), and the step attention kernels
  are latency-bound: a packed cache moved 112 → 111 µs. Reading fewer keys would gain at most ~10-15 % at 4k, and
  LSA's extra kernels (bucket scores, top-p, gather) can eat that.
- **Prefill:** past ~4000 tokens its attention dominates (≈ 2.7 of 3.5 s at 8000). There, block-sparse attention
  over position blocks could pay off, and position blocks fit the matrix-unit tiles better than Ward buckets.
  Not measured.

## Block-sparse prefill

`hybrid_int_gen sattn=W,N` (attn=fast, the GPU): block selection at the granularity the GPU prefill can skip
cheaply. The spec is `tern/intref_sparse.py`, and the reference decoder takes it as `Decoder(sparse=(W, N))` and
its `prefill`.

**The rule.** A prefill chunk is cut into query blocks of 64 positions from its start, and the keys into blocks of
64 from 0. Each query block of a global head reads:
- key block 0;
- every block from the key `max(0, a + 1 - W)` (a: the query block's first position) through its own;
- the N other blocks with the highest Quest bound `sum_d max(qs_d kmax_d, qs_d kmin_d)`. Here `qs` is the sum of the
  block's queries q^, and `kmax` / `kmin` are the block's per-dimension key max / min of k^ = s n. All integers;
  ties go to the later block.

The causal mask applies on top. These read every key, as before: local heads, chunks under 8 positions, and the
steps after the prompt. The selection is per head, not shared: the GPU's threadgroups are per head.

**The kernels** (`examples/hybrid_int_kernels.tern`):
- `sp_kst`: each key block's per-dimension max / min.
- `sp_sel`: each (row, head, query block)'s table of blocks, in ascending order, padded to `intref_sparse.nslots`
  (4 blocks = one 256-key virtual chunk of the ps_* kernels).
- `ps_qk` / `ps_st` / `ps_pv`: read the keys through the table (`ps_key`). Without `sattn=` they read the chunks
  as before.

The buffers replace the global class's every-chunk scores with `nslots / 4` virtual chunks, so the score buffer
also shrinks.

**Exactness.** `tests/test_sparse_prefill.py` checks the interpreter's simulation of the kernels (races, barriers,
the matrix units' exactness) against the reference, and the reference against the measurement script's `gblk`
arm. The cases: KVQ 1 / 4, 3 rows, quantized queries, chunks not aligned to 64, 1100 positions, one head per pass,
the packed cache, local heads. Each case also differs from the dense prefill, so keys were dropped. The compiled
GPU tests need Metal.

**Quality** on the same 3 PG-19 books, 4096 tokens, positions 1024-4095, W = 256, N = 4: block 0, 5 window blocks
and 4 chosen blocks, 640 keys per query block. Arms `gwin` (N = 0) and `gblk` of the script:

| arm | keys read | ΔNLL (Morocco / Theophrastus / Merriwell) | mean ΔNLL | top-1 | recall |
|---|---|---|---|---|---|
| gwin: block 0 + window blocks | 384 | +0.096 / +0.041 / +0.165 | +0.101 | 0.802 | 0.605 |
| gblk: + 4 blocks by the bound (`sattn=256,4`) | 640 | +0.041 / +0.010 / +0.075 | +0.042 | 0.852 | 0.717 |

That is within 0.01 nats of per-key LSA (+0.032 at 516 keys), at a granularity the matrix-unit tiles keep. Layer
0's recall is 0.28, the oracle's 0.26 above: block selection loses nothing extra there.

**Speed**, measured on the Mac's GPU with `scripts/research_lsa/time_prefill.sh`: the 114M model
(`pile5/step_14783`), a Project Gutenberg book, the median of 3 runs. There `tests/test_sparse_prefill.py` passes,
11 of 11, the compiled Metal tests included.

| prompt tokens | full attention | `sattn=256,4` | `sattn=256,2` |
|---|---:|---:|---:|
| 1024 | 114 ms | 116 ms (1.0×) | 113 ms (1.0×) |
| 2048 | 231 ms | 196 ms (1.18×) | 171 ms (1.35×) |
| 4096 | 477 ms | 317 ms (1.50×) | 304 ms (1.57×) |
| 8000 | 1287 ms | 589 ms (2.18×) | 566 ms (2.27×) |

- **At 1k there is nothing to skip:** block 0 and the 256-key window cover most of the prompt.
- **The gain grows with the prompt** as the skipped blocks become most of the keys: at 8000 a query block reads
  at most 640 of 8000 keys (8 %).
- **`256,2` is only ~4 % faster than `256,4` at 8k.** `256,4` is the setting whose quality was measured (+0.042
  nats), so it is the one to use.
- **Full attention here took 1.29 s at 8000 tokens,** not the 3.5 s of `docs/integer_hybrid.md`'s older table.

To rerun:

```sh
uv run pytest -q tests/test_sparse_prefill.py                          # the compiled GPU tests
scripts/research_lsa/time_prefill.sh RUN/step_N ids.npy 256,4 256,2    # prefill ms, dense vs sattn=, 1k-8k tokens
```

## Running

```sh
PYTHONPATH=. uv run python scripts/research_lsa/lsa_hybrid.py CKPT_DIR --docs docs.json --n-docs 3 \
    --top-k 256 --arms full,window,window_eq,block,lsa,lsa_pre,oracle --out res.jsonl
PYTHONPATH=. uv run python scripts/research_lsa/lsa_hybrid.py CKPT_DIR --docs docs.json --n-docs 3 \
    --kb 64 --qb 64 --nsel 4 --arms full,gwin,gblk --out res_blocks.jsonl
```

`docs.json` is a list of `{"title", "text"}` objects. Doc 0 is the PCA calibration doc, and the next `--n-docs`
are scored. The tokenizer is the checkpoint's parent `tokenizer.json`. One arm on one 4096-token doc takes about
5-7 minutes on CPU.
