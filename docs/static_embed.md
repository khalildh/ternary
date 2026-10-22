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
uv run python -m tern.compiler examples/static_embed.tern --run -- D=512 eta=983 out=table.npy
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
| BM25 (k1 1.5, b 0.75; our tokens, no stemming) | 50.4 | 43.3 | 66.0 | 54.1 |
| **ternary, D=512, one pass** (1466 steps of 2048 pairs) | **55.5** | **45.1** | **78.2** | **61.0** |
| ternary, D=512, a second pass (from the first's table) | 57.2 | 46.4 | 79.7 | 62.6 |
| ternary, D=512, one pass, `frac=5` (same eta) | 49.0 | 39.8 | 69.0 | 53.8 |
| float `static-retrieval-mrl-en-v1`, D=1024 | 78.6 | 69.2 | 95.3 | 82.7 |
| the same, cut to D=512 | 78.3 | 68.7 | 95.0 | 82.4 |

Step size (eta, Q16) at 200 steps, D=512 (MRR@10): 125829: 20.7, 31457: 26.0, 7864: 33.0, 3932: 37.4,
1966: 42.0, **983: 44.5**, 492: 43.7, 246: 41.8. (The trainer's default for the LM is 7864.)

Matryoshka (MRR@10 by dims kept):

| | D=512 | D=256 | D=128 |
|---|---|---|---|
| ternary, plain | 55.5 | 51.0 | 42.7 |
| ternary, `mrl=2` | 52.3 | 51.4 | 45.8 |
| float model | 78.3 | 77.0 | 74.6 |

Cost: 0.69 s per step on 4 x86 cores (1.07 s with `mrl=2`), 17 minutes per pass; 7.5 GB (the 1.5 GB of ids, a V x D
int64 gradient and its copies). The table is 30M trits: 6 MB at 5 trits per byte, against the float model's 125 MB.

## Reading

- The ternary table beats BM25 on the same tokens after one pass, and was still improving (49.5 at step 500, 53.0 at
  1000, 55.5 at 1466).
- It is well behind the float model, which had 13 datasets (GooAQ among them), batches of 2048 at learning rate 0.2,
  and 1024 float dims. Its own ranks also lose less to truncation: a float coordinate carries more than a trit.
- A second pass adds 1.7 (55.5 to 57.2: the accumulators restart, and the step size stays the same).
- The finer accumulators (`frac=5`) at the same eta flip a quarter as many trits per step and end lower (49.0);
  they need their own step size.
- Matryoshka moves accuracy from the full width to the prefixes: the summed gradients are normalized together, so
  the full-width loss gets a third of the step.

## Next

- A decaying step size over several passes; `frac=5` with its own eta sweep (the finer accumulators helped the
  integer MLPs in docs/neuroevolution.md).
- D=1024; larger batches (more negatives); a symmetric loss (answers to questions too).
- More data: the blog's other retrieval sets (all on Hugging Face).
- Speed of the trained embedder: encoding is `take_wsum` over trits, adds only.
