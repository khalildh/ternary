# Byte-level models with trit-coded bytes

Could a ternary model drop its tokenizer, embedding table and vocabulary softmax by working on
bytes, with each byte written as its 6-trit balanced-ternary code? This small proxy study
compares, at roughly matched compute, a BPE-token model against MEGABYTE-style byte-patch models
whose bytes go **in** through a table or through their trit code, and come **out** through a
256-way softmax or as six sequential 3-way choices. Code: `bytelevel/exp.py` (JAX, CPU);
results: `bytelevel/results.json`; test: `tests/test_bytelevel.py`.

**Short answer.** At this scale tokens win by a wide margin (1.64 vs ~2.13 bits per byte), as
expected: published byte-level parity (BLT, H-Net) needs far more compute. Between the byte
models:

- **Trit input helps a little, consistently.** All 5 runs with trit-coded input (2.121–2.141)
  beat all 3 runs with a learned 256-entry byte table (2.150–2.240): mean 2.13 vs 2.18. The code
  is not arbitrary: ASCII keeps digits, upper- and lowercase letters in contiguous ranges, so the
  leading trits already group similar bytes, a useful prior early in training.
- **A linear trit encoder is enough.** A purely linear map from the 7 code features confines
  every byte embedding to a 7-dimensional subspace, yet it matches the MLP encoder (2.125 vs
  2.132). The global model's concat-and-project of 4 bytes and the nonlinear blocks make up for it.
- **Trit output hurts, clearly.** Replacing the 256-way softmax by six 3-way choices costs
  0.44 bits per byte (2.569, 2 seeds); a deeper head that sees the hidden state and the trit
  prefix jointly is worse still (2.721). And the 256-way softmax is cheap at byte level
  (256 × d per byte), so the trit output saves nothing worth its cost.

The embedding-table saving comes from bytes, not trits: 32k tokens × 768 = 25.2M parameters,
256 bytes × 384 ≈ 98K, and the trit code takes that to a few thousand. What trits add is the
input prior above, and an exact, table-free input layer that fits the integer design.

## Setup

All models have ternary (BitNet b1.58: absmean trits, int8 activations, straight-through
estimator) projections, float norms/embeddings/heads, like `phase0/model.py`'s `bitnet` mode,
and the same global transformer: d256, 4 layers, 4 heads, SwiGLU FFN 704.

| variant | input | output | params (emb + head) | fwd FLOPs/byte |
|---|---|---|---|---|
| `tok` | BPE, 4096 vocab (2.70 bytes/token), 192-token context | tied softmax | 4.31M (1.05M) | 3.30M |
| `byte` | 257-entry table (256 + pad) | 256-way softmax | 3.93M (82K) | 2.64M |
| `tritin` | 6 trits + pad flag → ternary MLP (128 hidden) | 256-way softmax | 3.90M (59K) | 2.70M |
| `tritlin` | 6 trits + pad flag → ternary linear | 256-way softmax | 3.88M (34K) | 2.64M |
| `trit` | as `tritin` | 6 × 3-way, prefix added to a 1-layer head | 3.89M (48K) | 2.67M |
| `trit2` | as `tritin` | 6 × 3-way, 2-layer head on (h, one-hot prefix, step) | 3.91M (65K) | 2.90M |

Byte models: 512-byte context in patches of 4 bytes. The global model reads patch k−1's bytes
(concatenated embeddings, projected to d256) at patch k; its output is projected to 4 × 128 and
added to a 2-layer, d128 local model that predicts the 4 bytes of the patch, each conditioned on
the previous byte. Byte b is coded as the balanced ternary of b − 128, most significant trit
first. The trit output's loss, the sum of the six 3-way cross-entropies, is −log p(byte) over all
729 codes; mass on the 473 codes that are not bytes is wasted, so its bits per byte is an upper
bound (a renormalized decoder would do slightly better, not 0.44 better).

Training: 16M bytes per run (976 steps of 32 × 512 bytes; the token model gets the same bytes per
step), AdamW (0.9, 0.95, wd 0.05), lr 2e-3 with 97-step warmup and cosine decay to 5%, gradient
clipping 1.0, float32. Evaluated on the last 5% of the corpus (held out, contiguous). The token
model has ~25% more compute per byte than the byte models, which does not explain a 0.5 gap.
The runs in `results.json` predate the exact-denominator / UTF-8 tokenizer change to `exp.py`:
the `tok` number used the mean bytes per val token (off by ~2e-5 bits per byte) and a latin-1
tokenizer (0.14% of this corpus is non-ASCII); the byte variants are unaffected.

**Corpus.** The session that ran this could not reach HuggingFace, so instead of TinyStories /
FineWeb it used ~10 MB of English technical text: the repo's tracked `.md`/`.txt` files plus the
README/NEWS/changelog text under `/usr/share/doc`, repeated paragraphs removed
(`bytelevel/local_corpus.py`; the output depends on the machine). It is repetitive, so absolute
numbers are not comparable with the project's TinyStories / web runs.

## Results

Held-out bits per byte after 16M training bytes (all runs still improving):

| variant | seed 0 | seed 1 | seed 2 | mean |
|---|---|---|---|---|
| `tok` | 1.640 | | | 1.640 |
| `byte` | 2.240 | 2.159 | 2.150 | 2.183 |
| `tritin` | 2.123 | 2.132 | 2.141 | 2.132 |
| `tritlin` | 2.128 | 2.121 | | 2.125 |
| `trit` | 2.554 | 2.585 | | 2.569 |
| `trit2` | 2.721 | | | 2.721 |

The `byte` seed 0 run is the outlier; without it the trit-input gain is ~0.02–0.03 bits per byte, small
but on the same side in every pairing. At step 500 the gaps were larger (`byte` 2.59, `tritin`
2.42, `trit` 3.10), consistent with the code acting as an early-training prior that matters
less with more training.

## Reproduce

```sh
uv run --with "jax[cpu]" --with optax --with tokenizers python -m bytelevel.local_corpus corpus.txt
for v in tok byte tritin tritlin trit trit2; do
  uv run --with "jax[cpu]" --with optax --with tokenizers \
    python -m bytelevel.exp $v --data corpus.txt --bytes 16e6 --seed 0 --out run_$v.json
done
```

`--data` takes any text file (e.g. `data/TinyStoriesV2-GPT4-train.txt`). Each run took ~75 min on
one CPU core (4 in parallel on a 4-core machine).

## Next

- Rerun `byte` / `tritlin` / `tok` on TinyStories at d384 with 3 seeds and longer training: does
  the input prior survive, and how does the token gap move with compute?
- Drop the trit output. If a table-free output is wanted, a ternary-coded output should at least
  use a code learned from data (similar bytes sharing branches), not the fixed one.
- An integer version of the trit input layer (it is a ternary linear map of a trit vector) for
  the tern forward pass.
