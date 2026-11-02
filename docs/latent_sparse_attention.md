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

```sh
PYTHONPATH=. uv run python scripts/research_lsa/lsa_hybrid.py CKPT_DIR --docs docs.json --n-docs 3 \
    --top-k 256 --arms full,window,window_eq,block,lsa,lsa_pre,oracle --out res.jsonl
```

`docs.json` is a list of `{"title", "text"}` objects. Doc 0 is the PCA calibration doc, and the next `--n-docs`
are scored. The tokenizer is the checkpoint's parent `tokenizer.json`. One arm on one 4096-token doc takes about
5-7 minutes on CPU.
