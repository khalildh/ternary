# A ternary static embedder

A static embedding model has no transformer: a text's embedding is a pooled sum of per-token vectors from one table,
so encoding is a lookup and an add. Sentence Transformers trained float ones contrastively
([Train 400x faster Static Embedding Models](https://huggingface.co/blog/static-embeddings), Tom Aarsen):
`static-retrieval-mrl-en-v1` is a 30522 x 1024 float32 table over BERT's uncased WordPiece, mean-pooled, trained
with in-batch negatives (MultipleNegativesRankingLoss) and Matryoshka losses on 13 retrieval datasets.

Here the table is **ternary** and the whole training is integer: `examples/static_embed.tern` trains a V x D trit
table with the latent-free trit update (`examples/trit_update.tern`, docs/integer_update.md) on GooAQ
(question, answer) pairs.

## Pipeline

```sh
uv run --with pyarrow python -m static_embed.fetch          # data/static_embed/{train,test}.{q,a}.txt (GooAQ, 3.0M + 10k)
# a tokenizer: 3^10 = 59049 tokens, split1 pre-tokenizer, on 400k lowercased pairs (10 s)
uv run python -m tern.compiler examples/train_tokenizer.tern --run -- data/static_embed/tok_text.txt \
    data/static_embed/tokenizer.json 59049 4 0 "" split1
# ids: lowercased (ASCII), encoded, cut to T (questions 32, answers 96: 0.9 % of answers longer)
uv run python -m tern.compiler examples/static_embed_prep.tern --run -- data/static_embed/tokenizer.json \
    data/static_embed/train.a.txt data/static_embed/train.a 96 4      # 28 s for 762 MB; also train.q 32, test.*
uv run python -m tern.compiler examples/static_embed.tern --run -- D=1024 idf=5 wmax=4 out=table.npy
# a second pass: ... init=table.npy eta_end=246 seed=7 out=table2.npy
uv run python -m tern.compiler examples/static_embed_bm25.tern --run       # BM25 on the same pairs
uv run python -m static_embed.baseline                     # the float model (DIR/hf: its safetensors + tokenizer)
```

`tok_text.txt` is the first 400k questions and answers, interleaved, lowercased (`tr A-Z a-z`), each followed by an
`<|endoftext|>` line. The prep's ids equal HF tokenizers' on the ASCII-lowercased text (tests/test_static_embed.py).

## The model and its gradient

- **Embedding:** x = sum of the text's rows (`take_wsum` on the ptrit table: |x_i| <= T <= 127, an int8 vector), norm
  |x| = isqrt(sum x^2). Sum and mean pooling give the same cosines.
- **Loss:** InfoNCE over the batch (row i's positive is answer i, the other B - 1 answers its negatives), logits
  z_ij = scale cos(q_i, a_j) with scale 20, as MultipleNegativesRankingLoss. Integers: cos in Q16
  (floordiv(S_ij 2^16, |q_i| |a_j|), S = Q @ A^T on the int8 kernel), the softmax with `iexp` (Q30), p in Q16.
- **Gradient** (with g = p - I): dq_i = (1/|q_i|) (sum_j g_ij a_j/|a_j| - (sum_j g_ij c_ij) q_i/|q_i|), and da_j
  the same by columns, in units of 2^32. The two B x B products (g/|a|) @ A and (g/|q|)^T @ Q run on the int8 kernel:
  each row of the left factor is stochastically rounded to 7 bits by its own shift (`exact=1`: int64). The test
  checks both against a float reference (cosine > 0.9999 exact, > 0.997 int8).
- **Table gradient:** G = scatter_wadd of dq over the questions' tokens plus da over the answers' (V x D, int64),
  shifted into int32, into `U.update` (eta, gamma Q16). The update normalizes G by its running RMS, so the
  gradient's overall scale does not matter.
- **Matryoshka** (`mrl=k`): the same loss on the first D/2, ..., D/2^k dims too, their gradients added (widened with
  zeros).
- **Metrics:** each of the 10k test questions against all 10k test answers; the answer's rank is the number of
  answers with a strictly larger cosine (exact: S_ij |a_i| > S_ii |a_j|). MRR@10, R@1, R@10, NDCG@10 (one relevant).

The test split is the model's own held-out one: its `train.py` takes `train_test_split(test_size=10_000, seed=12)`
of GooAQ, which is `np.random.default_rng(12).permutation(n)[:10000]`, what `fetch.py` takes. So the float model
never trained on these pairs.

## Results

GooAQ test (10k questions against 10k answers), in %:

| model | MRR@10 | R@1 | R@10 | NDCG@10 |
|---|---|---|---|---|
| random trit table, D=512 | 17.8 | 13.5 | 28.1 | 20.2 |
| random trit table, D=512, token weights (`idf=5 wmax=4`) | 46.0 | 38.6 | 61.7 | 49.8 |
| BM25 (k1 1.5, b 0.75; our tokens, no stemming) | 50.4 | 43.3 | 66.0 | 54.1 |
| ternary, D=512, one pass (1466 steps of 2048 pairs) | 55.5 | 45.1 | 78.2 | 61.0 |
| the same, a second pass | 57.2 | 46.4 | 79.7 | 62.6 |
| the same two-pass table, weighted only at evaluation (`idf=5 wmax=4`) | 65.3 | 55.2 | 85.8 | 70.3 |
| ternary, D=512, weights, one pass | 70.7 | 60.5 | 90.0 | 75.4 |
| the same, a second pass with eta 983 → 246 | 72.1 | 62.1 | 91.1 | 76.7 |
| ternary, D=1024, weights, one pass | 72.4 | 62.5 | 91.4 | 77.0 |
| **ternary, D=1024, weights, a second pass with eta 983 → 246** | **73.3** | **63.2** | **92.2** | **77.9** |
| float `static-retrieval-mrl-en-v1`, D=1024 | 78.6 | 69.2 | 95.3 | 82.7 |
| the same, cut to D=512 | 78.3 | 68.7 | 95.0 | 82.4 |

**Token weights** (`idf`, `wmax`): each token's row enters the sum times w_v = clamp(floor(L_v / idf), 1, wmax), with
L_v = bitlen(n / (count_v + 1)) from the first 500k training rows (about log2 of its inverse frequency): `idf=5
wmax=4` gives "." and "the" weight 1, rare words 4. The same weights scale the token's gradient (scatter_wadd). The
sums stay int8 but for a few entries (5 of 5.1M answer entries clip at 127; the evaluation reports them). A trained
table learns some of this by itself (the 100 most frequent tokens keep 260 of 512 trits nonzero, the rest about 350),
but a trit row can only shrink to about half the norm that way, against weights 1 to 4.

Weights on the unweighted two-pass table (evaluation only): `idf=6 wmax=3` 63.9, `idf=5 wmax=4` 65.3, `idf=4 wmax=5`
65.4 (89 entries clipped), `idf=3 wmax=8` 65.8 (1395), `idf=2 wmax=12` 65.9 (46260).

Step size (eta, Q16) at 200 steps, D=512, no weights (MRR@10): 125829: 20.7, 31457: 26.0, 7864: 33.0, 3932: 37.4,
1966: 42.0, **983: 44.5**, 492: 43.7, 246: 41.8. (The trainer's default for the LM is 7864.)

Other screens at 200 steps (D=512, no weights, eta 983: 44.5): `scale=10` 39.4, `scale=40` 46.1, `scale=80` 45.4;
`gamma=49` 44.9, `gamma=788` 42.8; the same pairs as `B=4096` x 100 steps 42.9, `B=1024` x 400 46.6, `B=512` x 800
(scale 40) 45.7; `scale=40 B=1024` 46.4; `sym=1` (the answers' loss too) 43.6; `frac=5` at eta 3932 / 7864 / 15728:
28.8 / 30.9 / 25.3. With weights over a whole pass, scale 40 ended below 20 (68.3 against 70.7).

Matryoshka (MRR@10 by dims kept, no weights):

| | D=512 | D=256 | D=128 |
|---|---|---|---|
| ternary, plain | 55.5 | 51.0 | 42.7 |
| ternary, `mrl=2` | 52.3 | 51.4 | 45.8 |
| float model | 78.3 | 77.0 | 74.6 |

The D=1024 weighted table cut to its first 512 / 256 dims (no Matryoshka loss): 71.5 / 67.5.

Cost: 0.69 s per step on 4 x86 cores at D=512 (1.07 s with `mrl=2`), 1.28 s at D=1024; 17 / 31 minutes per pass;
7.5 GB at D=512 (the 1.5 GB of ids, a V x D int64 gradient and its copies). The D=1024 table is 60M trits: 12 MB at 5
trits per byte, against the float model's 125 MB.

## Out of domain: NanoBEIR

The blog's own benchmark: 13 small BEIR sets (zeta-alpha-ai/Nano*: about 50 queries against 2k to 6k documents
each), NDCG@10 with binary relevance, the mean over the sets. None of it is GooAQ, and the ternary tables (and their
tokenizer) saw only GooAQ.

```sh
uv run --with pyarrow python -m static_embed.nanobeir fetch          # DIR/nanobeir/<set>/{corpus,queries}.txt, qrels.tsv
# ids: static_embed_prep.tern with T = 1024 for documents (8192 for NanoTouche2020: 904 of its 5745 are longer), 128 for queries
uv run python -m static_embed.nanobeir baseline                      # the float model
uv run python -m tern.compiler examples/static_embed.tern --run -- eval_only=1 init=table.npy D=1024 idf=5 wmax=4 \
    save_weights=data/static_embed/weights_idf5_w4.npy             # the token weights the table was trained with
uv run python -m tern.compiler examples/static_embed_beir.tern --run -- table=table.npy \
    weights=data/static_embed/weights_idf5_w4.npy
```

`static_embed_beir.tern` sums in int64 (long documents would clip in int8) and ranks by S_qd / |d| with |d| to 10
fractional bits (with integer norms near-ties reordered: 41.12 against numpy's 40.54 on NanoMSMARCO; now equal).

| model | NanoBEIR NDCG@10 (mean of 13) |
|---|---|
| float `static-retrieval-mrl-en-v1`, D=1024 (here; the blog: 50.32) | 50.35 |
| BM25 (the blog's: bm25s with stemming) | 45.18 |
| float potion-base-8M (the blog's) | 44.21 |
| **ternary, D=1024, weights, two passes** | **42.06** |
| the same cut to D=512 | 40.12 |
| ternary, D=512, weights, two passes | 39.97 |
| ternary, D=512, no weights, two passes; weighted at evaluation | 33.63; 39.31 |
| float GloVe 6B 300d (the blog's) | 32.93 |

Per set (ternary D=1024 / float): ArguAna 33.0 / 41.2, ClimateFEVER 26.0 / 33.1, DBPedia 42.3 / 56.8,
FEVER 47.4 / 69.2, FiQA 30.4 / 36.5, HotpotQA 55.7 / 65.5, MSMARCO 40.5 / 40.4, NFCorpus 20.5 / 32.4, NQ 31.6 / 45.3,
Quora 84.6 / 89.5, SCIDOCS 26.2 / 26.4, SciFact 52.0 / 61.1, Touche 56.2 / 57.0.

Out of domain the gap is 8.3 points (in domain, on GooAQ, 5.3 MRR@10). The float model trained on 13 datasets, MS
MARCO among them, and the ternary one on GooAQ alone. Still the two are level on NanoMSMARCO, SCIDOCS and Touche; the
large gaps are FEVER, DBPedia, NQ and NFCorpus (claim verification, entities, Wikipedia passages, medical
abstracts), kinds of retrieval GooAQ's short web answers do not teach.

## Reading

- Token weights are the largest gain: at evaluation alone they add 8 points to a table trained without them, and
  trained with them one pass reaches 70.7 (15 points over the unweighted pass). A float table learns small norms for
  frequent tokens; a trit row cannot, so the weights supply them.
- The ternary table passes BM25 on the same tokens within a few hundred steps.
- D=1024 and a second pass with a decaying step size each add about 1.5 to 2; together 73.3, 5.3 below the float
  model, which had 13 datasets (GooAQ among them) and 1024 float dims.
- The finer accumulators (`frac=5`) and the symmetric loss did not help here; neither did larger batches at equal
  pairs (fewer steps).
- Matryoshka moves accuracy from the full width to the prefixes: the summed gradients are normalized together, so
  the full-width loss gets a third of the step.

## Next

- More data: the blog's other retrieval sets (MS MARCO, SQuAD, PAQ, ..., all on Hugging Face): the NanoBEIR gaps are
  where GooAQ has nothing like the task.
- Learned token weights (a small integer per token, trained with the table) instead of fixed counts.
- Speed of the trained embedder: encoding is `take_wsum` over trits, adds only.
