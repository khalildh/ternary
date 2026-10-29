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

- **Trit input helps a little on this corpus** (not on wikitext-2, below). All 5 runs with trit-coded input (2.121–2.141)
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

**A second, independent run on wikitext-2** ([below](#second-run-wikitext-2-smaller-models-3-seeds);
18 runs, d128 and d256, exact token bpb) agrees on tokens (BPE ahead by 0.69 bits per byte at
4 MB, 0.48 at 12 MB, seed sd <= 0.025) and on trit output (+0.43 over a softmax), but **not on
trit input**: there the trit code costs 0.17 bits per byte at 4 MB (3 seeds each, no overlap) and
0.09 at 12 MB against a byte table. So the trit-input effect is small and corpus-dependent
(repetitive technical text vs Wikipedia), within about ±0.1 of a table either way; its case rests
on being table-free and integer-friendly, not on accuracy.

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

## Second run: wikitext-2, smaller models, 3 seeds

An independent session (2026-10-19, Linux x86-64 container, JAX 0.11.2 CPU) ran the grid again on a
different corpus, after the exact-bpb change, with more seeds at a smaller size.

**Metric check.** bpb = (sum over scored units of -ln p) / ln 2 / (bytes those units cover).

- byte variants: every val byte in `n` windows of `ctx` bytes is scored; the denominator is
  `n * ctx`. The trit heads factor p(byte) into six conditional 3-way choices over 3^6 = 729
  codes of which only 256 are bytes, so their probability over bytes sums to <= 1: their bpb is a
  valid upper bound (they must also learn to stop wasting mass on the 473 non-byte codes).
- `tok`: window j holds tokens j*T .. j*T+T and scores tokens j*T+1 .. j*T+T; the denominator is the
  **exact** byte length of those tokens (sum of each token's byte-level symbols). The original code
  used (tokens scored) x (mean val bytes per token), which on wikitext-2 is off by 2e-5 relative:
  correct in practice, now exact.
- Context: `ctx` bytes for byte models, `round(ctx / bytes_per_token / 16) * 16` tokens for `tok`
  (at ctx = 256: 80 tokens = 284 val bytes, ~11% more context than the byte models get).

**Code changes (ee95d74).**

- valid UTF-8 text is BPE-tokenized as itself; it went through latin-1 before, which made every
  non-ASCII byte two byte-level base symbols (a small handicap for `tok`);
- the 95% train/val cut moves to a UTF-8 character boundary;
- exact bpb denominator for `tok` (above);
- `--cfg` (JSON config overrides), `--ctx`, `--log_every`, `--eval_every`, to run below the
  default scale. The defaults are unchanged.

The code itself was otherwise correct: causality of the global (patch k sees patches < k) and local
(byte i sees bytes < i of its patch plus the global state) models checks out, the trit code is
balanced ternary of b - 128 (tested), and `tests/test_bytelevel.py` passes.

**Corpus and setup.** No Apple Silicon and no `data/`; HuggingFace was not reachable, so the corpus is **wikitext-2
(raw text of the pytorch/examples copy: train + valid + test concatenated, 13.2 MB, 95/5 split
= 12.5 MB train / 659 KB val)**. The machine was shared with 7 other agents (load average 20-28 on
4 cores), so each run got well under one core.

Config (`--cfg '{"D":128,"d":64,"de":32}' --ctx 256 --batch_bytes 8192`): global D = 128, L = 4,
H = 4; local d = 64, Ll = 2; byte embedding de = 32; P = 4; V = 4096; AdamW lr 2e-3, cosine,
4 M training bytes (0.32 epoch, 488 steps of 8 KB) for the main grid; one 12 M-byte (~1 epoch)
run each of `tok`, `byte` and `tritin`. Same bytes seen, same context in bytes, same optimizer for all.

### Results: val bits per byte (lower is better; mean ± sample sd over seeds)

4 M training bytes, small config (D = 128):

| variant | params (emb/head) | fwd MFLOP/byte | seeds | val bpb @ 2 MB | **val bpb @ 4 MB** | per seed | wall-clock/run |
|---|---|---|---|---|---|---|---|
| `tok` | 1.34 M (0.52 M) | 0.77 | 3 | 2.062 | **1.959 ± 0.025** | 1.967, 1.978, 1.931 | 22 min |
| `byte` | 1.00 M (0.04 M) | 0.68 | 3 | 2.873 | **2.653 ± 0.005** | 2.649, 2.658, 2.654 | 15 min |
| `tritin` | 0.99 M (0.03 M) | 0.71 | 3 | 3.060 | **2.819 ± 0.027** | 2.792, 2.845, 2.821 | 12 min |
| `trit` | 0.99 M (0.03 M) | 0.69 | 2 | 3.572 | **3.247 ± 0.013** | 3.256, 3.238 | 21 min |
| `trit2` | 1.01 M (0.05 M) | 0.93 | 2 | 3.595 | **3.204 ± 0.015** | 3.215, 3.193 | 19 min |

12 M training bytes (~1 epoch), same config, seed 0 (val bpb along the run):

| variant | 2 MB | 4 MB | 6 MB | 8 MB | 10 MB | **12 MB** | wall-clock |
|---|---|---|---|---|---|---|---|
| `tok` | 2.066 | 1.886 | 1.804 | 1.751 | 1.717 | **1.706** | 39 min |
| `byte` | 2.898 | 2.531 | 2.371 | 2.272 | 2.210 | **2.185** | 25 min |
| `tritin` | 3.067 | 2.646 | 2.478 | 2.374 | 2.299 | **2.273** | 20 min |

(At 4 MB these runs are mid-schedule, so they differ from the 4 MB grid, whose cosine ends there.)

Default config (D = 256, d = 128, ctx 512, 16 KB batches; 3.9-4.3 M params), 4 M bytes = 244
steps, seed 0: `tok` **2.018**, `byte` **2.838** (14 / 18 min). Fewer, larger steps leave the
bigger models behind the small ones at this byte budget; the ranking does not change.

Total: 18 runs, ~3 h wall-clock on 2 shared cores.

### What it says about the tokenizer question

- **BPE tokens win clearly at this scale**: by 0.69 bpb at 4 MB (seed sd <= 0.025) and
  0.48 bpb at 12 MB, at matched bytes seen, context in bytes and roughly matched compute (tok
  spends 13% more FLOPs per byte, mostly in its 4096-way head; its extra params are the
  embedding table). The gap shrinks with data (0.83 at 2 MB -> 0.48 at 12 MB in the long run), as
  the byte models still have spelling to learn that BPE gets for free, but no crossover is in
  sight at <= 4 M params and <= 12 MB. Byte-level models are usually reported to match tokens
  only at far larger compute (MEGABYTE, BLT), so at the project's current scale **keep BPE**.
- **Trit-coded input costs a little here**: replacing the byte table by the 6-trit code through a
  small ternary MLP costs 0.17 bpb at 4 MB (no seed overlap) and 0.09 at 12 MB, shrinking with
  training; on the repo-text corpus above it gained 0.05. Either way it is within ~0.1 of a table,
  so a table-free, all-ternary byte front end is viable if bytes are ever used.
- **Trit-factorized output is not**: six sequential 3-way choices cost a further 0.4-0.5 bpb over
  a 256-way softmax with the same input (`trit` 3.25 vs `tritin` 2.82), and a deeper head
  conditioned on the trit prefix barely helps (`trit2` 3.20, with 35% more FLOPs/byte). Part of
  this is the 473 non-byte codes the head must learn to avoid; whatever the cause, keep a softmax
  over bytes (or tokens) at the output.

### Caveats

- Tiny models (1-4 M params) and short training (<= 1 epoch of 12.5 MB); conclusions about the
  crossover with scale cannot be drawn from this. Two to three seeds; seed spread is far below
  the gaps between variants, except `byte` vs `tritin` at 12 MB (one seed).
- Corpus is wikitext-2 (Wikipedia, tokenized with spaces around punctuation and `<unk>`), not
  TinyStories / FineWeb-Edu. The BPE tokenizer is trained on the same 12.5 MB.
- One learning rate (2e-3) for all; byte models may prefer a different one. `tok` gets ~11% more
  context in bytes (80 tokens = ~280 bytes vs 256).
- Ternary weights are simulated (straight-through, float master weights), not the integer
  kernels of the repo.

### The bigger run (Mac, JAX on CPU; there is no MLX port of `bytelevel/exp.py`)

Default config (D = 256, ctx 512), TinyStories, 200 M training bytes (~12k steps), three seeds:

```sh
mkdir -p runs/bytelevel && head -c 210000000 data/TinyStoriesV2-GPT4-train.txt > runs/bytelevel/ts210m.txt
for s in 0 1 2; do for v in tok byte tritin tritlin; do
  uv run --with "jax[cpu]" --with optax --with tokenizers python -m bytelevel.exp $v \
    --data runs/bytelevel/ts210m.txt --bytes 200e6 --seed $s --eval_every 2000 \
    --out runs/bytelevel/${v}_s$s.json > runs/bytelevel/${v}_s$s.log
done; done
```

Then, if `byte` / `tritin` close the gap, repeat at `--cfg '{"D":512,"L":8,"H":8,"d":256,"de":128}'`
to look for the crossover; `trit` / `trit2` are not worth more compute.

## Ternary code output heads (token model)

Can the output head of a token model be a **ternary code** instead of a float softmax table: each token a
codeword of trits, logits = C (W h), with W a small learned matrix? With a fixed code from an
error-correcting family (the ternary Golay [11,6,5] code, `ecoc/`, docs/golay_ecoc.md) the head would be
fixed trits plus one small matmul, decodable with syndromes and tolerant of 2 wrong trits per codeword.
`bytelevel/exp.py tok --head ...` (tests: `tests/test_bytelevel.py`):

| head | logits | rank |
|---|---|---|
| `tied` | h E^T (the input embedding table) | up to D |
| `golay:M` | C (W h): each token one codeword in each of M Golay codebooks (distinct M-tuples, random assignment), each trit a one-hot triple; W learned (33M x D) | 22M + 1 |
| `rand:L` | the same with a uniformly random code of L trits (the control for the Golay structure) | 2L + 1 |
| `lowrank:R` | A (W h), A (V x R) and W (R x D) learned floats (the same rank, a free subspace) | R |
| `ternlr:R` | the same with A ternary (absmean trits, straight-through): a learned trit code | R |
| `ternlf:R` | the same with A latent-free: int8 trits plus a float scale, stepped by the project's latent-free rule (below) | R |

Setup: the repo-text corpus above, BPE V = 4096 (2.7 bytes/token), `--cfg '{"D":128,"d":64,"de":32}' --ctx 256
--batch_bytes 8192 --bytes 6e6` (721 steps), seed 0, one core per run. The fixed-code heads start W at 0.02
(each logit sums 2-3 L entries of z; unit scale started them at 11.6 nats instead of ln 4096 = 8.3).

| head | rank | val bits per byte | vs `tied` |
|---|---|---|---|
| `tied` | 128 | **1.878** | |
| `lowrank:45` | 45 | 1.906 | +0.03 |
| `ternlr:45` | 45 | 1.953 | +0.08 |
| `golay:4` | 89 | 2.577 | +0.70 |
| `golay:2` | 45 | 2.821 | +0.94 |
| `rand:22` | 45 | 2.817 | +0.94 |

- **Rank is cheap**: a learned rank-45 head loses 0.03 (the softmax bottleneck is small here).
- **A fixed code is not**: at the same rank 45, fixing the subspace costs 0.9 bits per byte, and doubling
  the Golay codebooks (rank 89) still loses 0.7. With a fixed assignment, related tokens get unrelated logit
  patterns.
- **The Golay structure does nothing for prediction**: Golay and random trits are equal (2.821 vs 2.817). Its
  distance only protects a hard-decision decoder.
- **A learned trit code works**: `ternlr:45` loses 0.08. The ternary output head has to be learned, like a
  tokenizer, not assigned.

### Rank, learned trits, learned assignment, and the input side

The same setup (D = 128, V = 4096, 6 M bytes, 721 steps); where two seeds were run, both are given.

**Full rank.** The hidden width is 128, so a rank-128 head has no rank handicap:

| head | rank | seed 0 | seed 1 | mean | vs `tied` |
|---|---|---|---|---|---|
| `tied` | 128 | 1.878 | 1.878 | 1.878 | |
| `lowrank:128` (separate float head) | 128 | 1.800 | | 1.800 | −0.08 |
| `ternlr:128` (learned trit code) | 128 | 1.833 | 1.826 | **1.830** | −0.05 |

The learned trit head beats the tied float table; most of that is having a separate output table at all
(`lowrank:128`), and the cost of trits over floats at the same shape is 0.03. Seed spread: 0.000 (`tied`),
0.007 (`ternlr:128`).

**A Golay code with a learned assignment** (`golaylearn:M`): each token keeps a latent of 11M one-hot triples,
snapped in every forward pass to the nearest Golay codeword per block, gradients straight through (as VQ-VAE
codebooks). Rank 45 throughout:

| head | seed 0 | seed 1 | mean |
|---|---|---|---|
| `golay:2` (random fixed assignment) | 2.821 | 2.823 | 2.822 |
| `golaylearn:2` | 2.121 | 2.132 | **2.126** |
| `ternlr:45` (free learned trits) | 1.953 | 1.950 | 1.951 |

Learning the assignment recovers 0.70 of the 0.87 gap; 4064 / 4054 of the 4096 tokens moved. But the snapping
leaves only 1940 / 2026 **distinct** codeword pairs: about half the tokens share a pair with another token
(identical logits, undecodable), so this is not yet a valid code, and part of the gain comes from that
freedom. A one-to-one assignment (periodic greedy reassignment on the host) is `golay1to1`, below.

**The input side** (`--emb`): the embedding table replaced by a fixed code times a learned 3L x D matrix, every
run with the same separate float head (`--head full`):

| input embedding | rank | val bits per byte | vs table | parameters |
|---|---|---|---|---|
| learned table | 128 | **1.770** | | 524k |
| `golay:4` | 89 | 1.911 | +0.14 | 17k |
| `rand:44` | 89 | 1.906 | +0.14 | 17k |
| `golay:2` | 45 | 1.929 | +0.16 | 8k |

A fixed code is cheaper at the input than at the output (the layers after it are nonlinear and can decode
any injective code) but not free: 0.14 bits per byte at 4096 tokens, against no cost for a fixed 7-feature
byte code (`tritlin` above, 256 symbols). Golay and random codes are again identical.

**Conclusion.** Fixed codes lose at both ends of the model, learned codes work, and the Golay structure never
changes prediction accuracy (it is a decoding property: it protects a hard-decision decoder against wrong
trits). The ternary output head that works is a **learned** trit code (`ternlr`), trained like every other
BitLinear layer: 0.03 bits per byte behind a float head of the same shape, ahead of the tied embedding. The
next test is that head on the 32k-token hybrid (`phase0/model.py`, where the head is the last float layer).

### A one-to-one learned Golay assignment

`golaylearn` lets tokens collide; `golay1to1:M` keeps the assignment a bijection. The code the forward pass
uses is a host-side table (V, M) of codeword indices (started at `golay:M`'s random assignment, so the run
starts exactly where `golay:2` started), passed to the jitted step as an argument; each token's latent (11M
one-hot triples) only receives the straight-through gradients, as in `golaylearn`. Every `--reassign_every`
steps (20) the table is recomputed greedily on the host: each 33-wide block of a latent scores the 729
codewords (latent block · codeword one-hot); tokens are taken in order of decreasing training frequency and
each gets its best-scoring M-tuple not yet taken, over the combinations of its top-8 codewords per block
(`--reassign_topk`), falling back to its current tuple or a random free one if all 64 are taken. Same setup as
above (rank 45, 721 steps):

| head | seed 0 | seed 1 | mean | distinct tuples | tokens moved |
|---|---|---|---|---|---|
| `golay:2` (random fixed assignment) | 2.821 | 2.823 | 2.822 | 4096 | 0 |
| `golaylearn:2` (collisions allowed) | 2.121 | 2.132 | 2.126 | 1940 / 2026 | 4064 / 4054 |
| `golay1to1:2` (bijection) | 2.182 | 2.181 | **2.182** | 4096 / 4096 | 4050 / 4047 |
| `ternlr:45` (free learned trits) | 1.953 | 1.950 | 1.951 | | |

The table stays a bijection (4096 distinct pairs, checked every reassignment), and the bijection costs 0.06
bits per byte against the colliding `golaylearn` (2.182 vs 2.126): most of the learned-assignment gain was
real, not collisions. Frequent tokens get what they ask for, rare ones compete for the same codewords: by the
end 521 / 522 of the 4096 tokens (the rarest) found all 64 of their top-8 x top-8 pairs taken at the last
reassignment and fell back, and the tokens that moved (4050 / 4047) match `golaylearn`'s (4064 / 4054).

**Conclusion.** A valid Golay code with a learned one-to-one assignment recovers 0.64 of the 0.87 bits per
byte between the random assignment and the free learned trit code (2.182 against 2.822 and 1.951), so it is a
decodable code that works, but it does not approach `ternlr:45`: the remaining 0.23 is the cost of restricting
the rows to Golay codewords (and a one-hot latent that only moves by snapping) rather than letting every trit
be learned, which the fixed structure buys back only as hard-decision error correction.

### The latent-free trit head (`ternlf:R`)

`ternlr` learns its trits the BitNet way: a float latent, ternarized in the forward pass, trained by AdamW
through a straight-through estimator. `ternlf:R` is the same head with this project's training method
instead: A is stored as int8 trits plus one float per-tensor scale (as a `latent_free` BitLinear in
`phase0/model.py`), there is no float master copy, and after each AdamW step of the other parameters the trits
are stepped by the latent-free rule of `phase0/optim.py` (`LatentFree`, ported to JAX in `exp.lf_update`) from
the gradient w.r.t. the effective weight scale·A: the gradient is normalized by a bias-corrected EMA of its mean
square (β = 0.99), accumulated per weight as a = (1 − γ) a + γ ĝ, and a trit moves one notch against sign(a)
where |a| > τ (clipped to ±1; a reset to 0 where it moved). Hyperparameters are the trainer's defaults
(`phase0/train.py` "ternary-latentfree"): γ = 10⁻² peak on the same warmup-cosine schedule as the AdamW
learning rate (to 0.1 γ), τ = 0.05, deterministic flips, float32 accumulators; the scale is trained by AdamW
(not weight-decayed). `--lf_frac F` gives the int8 accumulator with F fractional bits of docs/integer_update.md
(stochastic rounding; implemented and tested, not run here). Same setup as above (D = 128, V = 4096, 6 M bytes,
721 steps), no tuning:

| head | rank | seed 0 | seed 1 | mean | vs `ternlr:128` |
|---|---|---|---|---|---|
| `lowrank:128` (float A) | 128 | 1.800 | | 1.800 | −0.03 |
| `ternlr:128` (STE trits) | 128 | 1.833 | 1.826 | 1.830 | |
| `ternlf:128` (latent-free trits) | 128 | **1.804** | **1.802** | **1.803** | −0.03 |
| `tied` | 128 | 1.878 | 1.878 | 1.878 | +0.05 |

The latent-free trits moved 178k / 172k of the 524k entries from their initial values (29% zeros at the end,
the scale grew from 0.07 to 0.165); the trailing eval points were 2.11 / 2.15 (step 200), 1.93 / 1.94 (400),
1.83 / 1.83 (600).

**Conclusion.** With the project's default hyperparameters and no float latent, the latent-free update beats
the STE-trained trit head by 0.03 bits per byte on both seeds (four times the seed spread) and reaches the
float head's number (1.803 vs 1.800). On this head, storing trits plus a one-float accumulator costs nothing
against the BitNet recipe. Not run yet: `ternlf:45`, the `frac` accumulator, and other γ.

### The latent-free trit embedding (`--emb ternlf:R`), and both tables as trits

The input side with a **learned** latent-free trit code (V x R int8 trits, a scale, a learned R x D matrix; the
same rule as the head's, `--emb ternlf:R`), every run with a separate float output table (`--head full`); and the
fully-trit vocabulary interface (trit embedding and trit head). Same setup (D = 128, V = 4096, 6 M bytes, 721
steps):

| input embedding | output head | seed 0 | seed 1 | mean | vs float tables |
|---|---|---|---|---|---|
| learned float table | float table (`full`) | 1.770 | 1.777 | **1.774** | |
| `ternlf:128` | float table | 1.803 | 1.807 | 1.805 | +0.03 |
| `ternlf:128` | `ternlf:128` | 1.841 | | 1.841 | +0.07 |
| fixed `golay:4` (above) | float table | 1.911 | | 1.911 | +0.14 |

The trit embedding moved 228k / 221k of its 524k trits (27% zeros, scale 0.28). So a learned trit code at the
input costs 0.03 bits per byte against a float table (a fixed code cost 0.14), the trit head costs 0.03 against a
*direct* float table (`full`, 1.770; the earlier "matches float" compared `ternlf:128` with the factored float
head `lowrank:128`, 1.800, which is itself 0.03 behind the direct table), and both tables as trits cost 0.07, with
seed spreads of 0.004-0.007. The whole vocabulary interface of the model can be learned trits for less than a tenth
of a bit per byte at this scale.

### Porting the latent-free head to the model (`phase0/model.py`)

The `ternlf:R` head and embedding are now options of the MLX model, so the comparison above can be run on the
real 114M hybrid (the `100m` preset: d 768, 12 layers, V 32k) instead of the JAX proxy:

- `ModelConfig.head`: `tied` (the default: today's behaviour, logits = h Eᵀ), `untied` (a separate float
  V x D `Linear`), or `lf:R` (`LFHead`: a float `Linear(D, R)` without activation quantization into a
  `latent_free` `Linear(R, V)`, logits = q(h Wᵀ)(s A)ᵀ with A the V x R trits and s one float; q is the int8
  per-token activation quantization every BitLinear applies). `ModelConfig.emb`: `table` (the default) or `lf:R`
  (`TritEmbedding`: V x R latent-free trits `weight` with one `scale` times a learned R x D float `proj`,
  e_t = (s A)[t] P). Both reuse the storage convention of a `latent_free` `Linear` (`weight` = the trits as a
  float array, `scale` shape (1,)), so `phase0.optim.LatentFree` steps them with no new optimizer code: the
  trainer's `make_optimizer` now puts every `latent_free` module's `weight` (BitLinears, `head.codes`, `embed`)
  under `LatentFree` and the rest under the run's float optimizer, on any run (a float run with an `lf` head
  gets the `ternary-latentfree` defaults for γ / τ / β). Trits start as `ternary_codes` of a N(0, 1/R) matrix
  (rows of s·A of norm ≈ 1), `proj` / W at std 0.02 / 1/√D, as in `bytelevel/exp.py`. The trits' gradient is
  the gradient w.r.t. `weight` (i.e. s × the gradient w.r.t. the effective weight, as for every latent-free
  BitLinear; the rule normalizes the gradient per tensor, so the factor only matters as s drifts), where
  `exp.py` divides by s first.
- `phase0/train.py`: `--head tied|untied|lf:R`, `--emb table|lf:R` (`--emb lf:R` needs an untied or lf head).
  The start-up line, `config.json` and `summary.json` report the configuration and the parameter / trit
  counts of the embedding and the head (`emb_params`, `head_params`, `emb_trits`, `head_trits`; a tied head
  counts 0: it is the table), so tied vs untied vs `lf:R` E is in every run's record. With an `lf` head every
  `--log-every` line also carries the head trits' zero fraction, how many moved since the start and the scale
  (`head_zeros`, `head_moved`, `head_scale`; the per-eval `flip_rate` / `zero_frac` now include the head's and
  embedding's trits).
- `phase0/lf_head_ref.py`: a numpy reference for the head forward (`lf_head_forward`) and one `LatentFree`
  step (`lf_step`: normalization, accumulator, `det` / `soft` flips, `zero` / `sub` / `none` resets, the `frac`
  accumulator), the thing both ports are checked against in `tests/test_lf_head.py`: `exp.lf_update` where
  jax is installed, the MLX `LFHead` / `TritEmbedding` / `LatentFree` and a smoke-preset `Transformer` with
  `head="untied"` and `head="lf:32", emb="lf:32"` where MLX runs (skipped on Linux).

The comparison on the Mac, one run per head (the 114M preset, 50 M tokens is the default budget):

```sh
uv run python -m phase0.train --run ternary-latentfree --head tied   --name lfhead-tied
uv run python -m phase0.train --run ternary-latentfree --head untied --name lfhead-untied
uv run python -m phase0.train --run ternary-latentfree --head lf:768 --name lfhead-lf768
uv run python -m phase0.train --run ternary-latentfree --head lf:768 --emb lf:768 --name lfhead-lf768-emb
```

Use full rank (R = D = 768): the trained hybrid's E uses all of its rank (below), so a factored code at R < D
starts from a bottleneck the small proxy never had (there R = D = 128).

GPU runs on the Mac are queued through the `runs/night.log` brackets. The MLX port is the quick comparison;
**the real target is the integer trainer** (`examples/hybrid_int_train.tern`: the trit update with the finer
accumulator `frac` F = 5 of `docs/integer_update.md`) on the 32k tied embedding, where the head is the last
float layer of the hybrid. That port, a V x R trit head stepped by the integer update next to the model's
other trit matrices, is the follow-up once the MLX numbers say which R (and whether the embedding side too)
is worth it.

### Not a conversion recipe: a post-hoc trit E on the 114M hybrid

The results above **train** the trit code from scratch with the latent-free rule. Converting a trained float
E after the fact is a different operation, and it fails. On the 114M hybrid (d 768, 12 layers, V 32k, tied int8
E), replacing E post hoc, with no training, and measuring held-out loss (nats per token) on the mixed corpus and
on chat:

| E variant | mix | chat |
|---|---|---|
| original int8 E | 2.8129 | 1.9794 |
| requantized (a control for the swap itself) | 2.8132 | 1.9794 |
| full rank, ternarized (32k x 768 trits, threshold 0.7) | 3.31 (+0.50) | |
| rank 512, float factors | 3.1919 (+0.38) | 2.3911 (+0.41) |
| rank 384, float factors | 3.4916 (+0.68) | 2.7248 (+0.75) |
| rank 512, ternarized factor | 7.0405 (+4.2) | 6.6446 |
| rank 384, ternarized factor | 7.5478 (+4.7) | 7.3957 |

- **The trained E uses its full rank**: a float factorization alone costs 0.38-0.68 nats (rank 384 keeps 85% of
  E's energy). What bounds a factorization is the hidden width D, not the vocabulary: E is V x D, so rank 384 is
  half of the possible 768, and in the proxy above R = D = 128 was full rank. So a trit E for the hybrid should
  be **full rank**, not factored.
- **Ternarizing a low-rank factor after training destroys the model** (+4.2 to +4.7 nats, near no information),
  as post-hoc quantization without training in the loop generally does (it is why BitNet trains with it).
- **Full-rank post-hoc ternarization costs +0.50 nats**: not small, but far from destroyed, which makes a
  **recovery fine-tune** worth trying: start from the ternarized E and train it (and the model) with the
  latent-free rule for a short phase. That, and a trit E learned from scratch at full rank (first on a d192 /
  d384 proxy against the tied float E), are the two experiments; neither is run yet.

The small-scale results in this document are evidence that a trit vocabulary table **can be learned**; they say
nothing about converting one.

## Factored output heads at large vocabularies

Which output head should the planned 3^11 = 177,147-token vocabulary use (docs/next_pretraining.md, "The output
head for 3^11 tokens")? A flat softmax over 177k tokens would be ~160 % of a d768 model's compute; the factored
heads score ~1k rows per position. This study measures their cost in bits per byte on the token proxy at
V = 3^6, 3^8, 3^9, how it changes with depth, how much the grouping matters, the "both at once" schemes (a group
scorer on a flat model, mixed flat + two-level training), the streaming flat loss, and decoding. Code:
`bytelevel/factored_head.py` (JAX, CPU; tests `tests/test_factored_head.py`), the grid `bytelevel/factored_grid.py`,
the corpus `bytelevel/gutenberg_corpus.py`; results: `bytelevel/results/factored_heads.json` (summary) and
`bytelevel/results/factored/v<V>/<run>.json` (every run).

**Short answer.** The two-level head is viable at 3^11 and the 48k fallback is not needed: with context-vector
groups it is 0.01 worse than the tied flat softmax at V = 729 and 0.03-0.04 better at 6561 and 19683, and with an
untied shared group embedding G it is better at every V (-0.012, -0.043, -0.058), matching a flat head with its
own output table at 19683 for 20k extra parameters instead of 2.5M. **The cost does not grow with depth; it
shrinks**: every factored head gains on the tied flat from V = 729 to 19683 (0.01-0.03 bits per byte per trit
level). The grouping matters (context vectors beat id order, frequency balancing and Brown classes by
0.02-0.05). The "both at once" schemes do not work as specified: mixed training keeps the fast (two-level) mode
good but lets the exact (flat) mode drift by +0.04 to +0.69, and a scorer on a trained flat model loses
0.02-0.09 in fast mode. Recommendation: **two-level, 243 x 729, context-vector groups from the current model,
untied G, trained two-level only**; the two-level product is itself the exact full distribution when one is
needed. Trees with context-vector groups are better still (-0.11 at 19683), but each node has its own rows
(+3.8M parameters at V = 19683, more than the rest of the proxy; ~200M at 3^11 x d768), and how much of their gain
comes from those parameters is untested.

### Setup

- **Corpus.** FineWeb-Edu and TinyStories were not reachable from the cloud container (huggingface.co is
  blocked by its network policy), so the corpus is 201 Project Gutenberg books cloned from the GITenberg
  repositories on GitHub (`bytelevel/gutenberg_corpus.py --list bytelevel/results/factored/gutenberg_books.txt
  --clone`; 101.9 MB; header and license cut; books in a fixed pseudo-random order, the last 5% held out: a few
  whole books, 5.09 MB). English prose, not web text: absolute numbers are not comparable with FineWeb.
- **Tokenizers.** Byte-level BPE (HF `tokenizers`, ByteLevel pre-tokenizer after single-digit splitting) with
  V = 729, 6561, 19683: 2.14, 3.16, 3.58 bytes per token. Deterministic: the corpus and token arrays have the
  same sha256 on every machine that ran (`bytelevel/results/factored/corpus.json`).
- **Model.** exp.py's token proxy: D = 128, 4 layers, 4 heads, BitNet b1.58 ternary weights, context 256 bytes,
  16 kB batches, 20 M training bytes per run (~1220 steps), AdamW lr 2e-3, warmup and cosine. Metric: val bits per
  byte over the whole held-out tail (exact bytes per token). Seeds 0 and 1 for the main comparisons: the seed
  spread is 0.0006-0.004 (flat 2.432 / 2.432, 2.255 / 2.254, 2.209 / 2.205; two-level ctx 0.004-0.006), so
  differences above ~0.01 are real for this setup (one corpus, small models, short training).
- **Flat losses** stream over chunks of 2187 rows of E (Cut Cross-Entropy, below); the first four V = 19683 flat
  runs used the materialized loss, which the test shows equal to float tolerance.
- **Heads.** `tied`: flat, logits h E^T (the baseline). `full`: flat with its own V x D output table. `two`:
  3^a groups x 3^b tokens (27 x 27, 81 x 81, 81 x 243; 243 x 729 at 3^11): a softmax over the groups (one row and
  a bias per group) times a softmax over the true group's tokens with the rows tied to E. `tree`: 3-ary, depth
  log3 V, every node a 3-way softmax with its own rows and biases; `tree9`: 9-way nodes, half the depth.
  `--G`: E[t] = R[t] + G[group(t)], G one row per group started at 0, tied to the group scorer's rows or untied.
- **Groupings** (a permutation table token -> leaf; leaves of a group are contiguous): `id` (BPE id order),
  `freqbal` (each node's children get equal training frequency, exact sizes), `brown` (size-balanced classes of
  the class-bigram LM, the exchange algorithm as hard EM under a size cap, 10 passes over the bigram counts),
  `ctx` (per token the mean final hidden state at the positions just before its occurrences, over 4 M training
  tokens of the flat model with its own table; tokens seen < 50 times mixed toward the mean of their two BPE
  parents' vectors; recursive balanced 3-way k-means on the unit vectors, the two-level groups being the top a
  levels), `ctx-regroup` (ctx, then at 50% of the steps a balanced k-means of the model's own unit token rows
  into 3^a groups started at the current groups' centroids).
- **Group scorer on a flat model** (`scorer`): the flat model of seed 1 frozen, a group scorer (one row and a bias
  per group) trained for 4 M bytes by cross-entropy to the flat group probabilities (log of the sum of each
  group's tokens' flat probabilities); exact mode = the flat model, fast mode = the scorer's groups times the
  flat rows' in-group softmax.
- **Mixed** (`mix<k>`): the two-level loss everywhere plus, at a random 1/k of the positions, the streaming flat
  loss and the scorer's distillation to the flat group probabilities; `mix16decay`: 1/4 in the last 20%.

### Results: val bits per byte, gap to the tied flat softmax (same seed; negative = better)

| head | V = 729 (n = 6) | 6561 (n = 8) | 19683 (n = 9) |
|---|---:|---:|---:|
| flat, tied (bits per byte) | 2.432 / 2.432 | 2.255 / 2.254 | 2.209 / 2.205 |
| flat, own output table | -0.072 | -0.089 | -0.055 |
| two-level, id order | +0.034 / +0.029 | +0.021 / +0.018 | -0.012 |
| two-level, frequency-balanced | +0.026 | +0.012 | +0.000 |
| two-level, Brown classes | +0.044 | +0.003 | -0.022 |
| two-level, context vectors | +0.013 / +0.009 | -0.024 / -0.029 | -0.039 / -0.032 |
| two-level, context vectors, regrouped at 50% | +0.057 | +0.036 | +0.000 |
| two-level, id + G tied | +0.057 | +0.038 | – |
| two-level, id + G untied | +0.018 | +0.005 | -0.018 |
| two-level, ctx + G tied | +0.035 | -0.007 | – |
| two-level, ctx + G untied | -0.012 | -0.043 | -0.058 |
| tree (3-way), id order | +0.016 | -0.007 | -0.035 |
| tree (3-way), context vectors | -0.028 | -0.079 | -0.106 |
| tree (9-way), context vectors | -0.038 | -0.086 | -0.107 |

Bits per token by frequency bucket (training-frequency rank: top 10% of the vocabulary, middle 40%, bottom 50%; seed 0):

| head | V | top 10% | middle 40% | bottom 50% |
|---|---:|---:|---:|---:|
| tied | 729 | 4.33 | 6.01 | 6.93 |
| tied | 6561 | 5.65 | 9.71 | 11.28 |
| tied | 19683 | 6.16 | 12.22 | 14.88 |
| full | 729 | 4.17 | 5.86 | 6.74 |
| full | 6561 | 5.44 | 9.30 | 10.79 |
| full | 19683 | 6.00 | 11.94 | 14.58 |
| two-id | 729 | 4.38 | 6.10 | 7.04 |
| two-id | 6561 | 5.67 | 9.84 | 11.48 |
| two-id | 19683 | 6.14 | 12.18 | 14.60 |
| two-ctx | 729 | 4.34 | 6.06 | 6.95 |
| two-ctx | 6561 | 5.59 | 9.61 | 11.06 |
| two-ctx | 19683 | 6.11 | 11.88 | 14.22 |
| two-ctx-Guntied | 729 | 4.31 | 5.98 | 6.89 |
| two-ctx-Guntied | 6561 | 5.55 | 9.52 | 10.96 |
| two-ctx-Guntied | 19683 | 6.06 | 11.77 | 14.13 |
| tree-id | 729 | 4.32 | 6.06 | 7.11 |
| tree-id | 6561 | 5.60 | 9.75 | 11.31 |
| tree-id | 19683 | 6.09 | 12.11 | 14.03 |
| tree-ctx | 729 | 4.25 | 5.97 | 6.86 |
| tree-ctx | 6561 | 5.47 | 9.36 | 10.74 |
| tree-ctx | 19683 | 5.96 | 11.54 | 13.35 |
| tree9-ctx | 729 | 4.25 | 5.93 | 6.83 |
| tree9-ctx | 6561 | 5.45 | 9.33 | 10.74 |
| tree9-ctx | 19683 | 5.96 | 11.53 | 13.32 |

- **Factored heads lose nothing at this scale, and gain with V.** Two-level with arbitrary (id) groups is +0.03
  at V = 729 and -0.01 at 19683; with context-vector groups +0.01, -0.03, -0.035; the trees likewise. The likely
  reason for the trend: the tied flat head is the weakest flat head (its own table is 0.055-0.09 better), and the
  factored heads' extra rows (group rows, node rows) and the in-group softmax over a few hundred related tokens
  help more as V grows and each token is rarer.
- **The grouping matters, and it has to come from a model.** Context vectors are the best two-level grouping at
  every V (0.02-0.05 better than id order); frequency balancing helps a little at small V and not at 19683;
  Brown classes are the worst at 729 and the second best at 19683 (-0.022).
- **G untied helps, G tied hurts.** Untied, G is worth a further 0.02 at every V and brings two-level level with
  the flat head that has its own 2.5M-parameter table (2.151 vs 2.153 at 19683). Tied to the group scorer's rows
  it costs 0.02-0.03 (with id and with ctx groups, V = 729 and 6561): one vector apparently cannot be both the
  group's shared meaning and the direction that scores it.
- **Trees with context-vector groups are the best heads** (-0.028, -0.079, -0.106; the 9-way tree equal to the
  3-way one at half the depth) and the best on rare tokens (13.3 bits per bottom-bucket token at 19683 vs 14.9
  for the tied flat). But they carry their own rows at every node, ~1.5 V x D: 3.8M parameters at V = 19683, more
  than the rest of the model, against 10k for the two-level group scorer. At 3^11 x d768 that is ~200M parameters,
  so a tree is only a candidate with its leaf rows tied to E (not tested).
- **Regrouping mid-training, as done here, hurts at every V**: at 50% of the steps it moved 54-80% of the
  tokens to other groups (392 / 729, 5213 / 6561, 11316 / 19683); the val loss on a 400-window slice jumped
  from 2.57 / 2.26 / 2.17 to 4.33 / 5.06 / 4.85, was back near the old level ~150 steps later, and the runs ended
  0.04-0.06 worse than keeping the context-vector groups (+0.057 / +0.036 / +0.000 vs +0.011 / -0.026 / -0.036).
  A gentler regroup (capped moves, the group rows refitted to their new members before training goes on) would
  be needed; the plan's "small bump that recovers" is not what happened.

### Exact and fast modes: the group scorer and mixed training

| run | V | fast mode | exact mode | KL(flat groups ‖ scorer), bits | group offset sd |
|---|---:|---:|---:|---:|---:|
| scorer-ctx | 729 | +0.086 | +0.000 | 0.142 | 0.09 |
| scorer-ctx | 6561 | +0.032 | +0.000 | 0.089 | 0.11 |
| scorer-ctx | 19683 | +0.017 | +0.000 | 0.099 | 0.08 |
| mix4-ctx | 729 | +0.027 | +0.042 | 0.104 | 0.11 |
| mix4-ctx | 6561 | -0.012 | +0.047 | 0.219 | 0.26 |
| mix4-ctx | 19683 | -0.018 | +0.135 | 0.324 | 0.32 |
| mix16-ctx | 729 | +0.014 | +0.094 | 0.313 | 0.26 |
| mix16-ctx | 6561 | -0.024 | +0.235 | 0.815 | 0.41 |
| mix16-ctx | 19683 | -0.031 | +0.370 | 1.014 | 0.60 |
| mix64-ctx | 729 | +0.007 | +0.285 | 0.972 | 0.56 |
| mix64-ctx | 6561 | -0.021 | +0.520 | 2.072 | 0.78 |
| mix64-ctx | 19683 | -0.035 | +0.686 | 2.466 | 1.00 |
| mix16decay-ctx | 729 | +0.019 | +0.075 | 0.199 | 0.18 |
| mix16decay-ctx | 6561 | -0.008 | +0.189 | 0.485 | 0.32 |

- **Mixed training keeps the fast mode, not the exact mode.** The fast (two-level) mode of mixed training is as
  good as plain two-level training (mix16 at 6561: 2.2307 vs 2.2311), so the sampled flat loss does not hurt it.
  But the flat mode drifts: the in-group softmax is unchanged by a constant added to a group's scores, so
  two-level training leaves each group's score level free, and the flat loss on a sample of positions does not
  pin them: at V = 19683 +0.135 (1/4), +0.370 (1/16), +0.686 (1/64), and the drift grows with V at every
  fraction (1/16: +0.094, +0.235, +0.370). The group offsets' spread (log of the flat over the scorer group mass,
  weighted sd) grows from 0.1 to 1.0 nats as the flat fraction falls and V grows. A denser flat phase at the end
  (1/4 in the last 20%) only removes a fifth of the drift. No flat fraction tried keeps the two modes within
  0.01; even 1/4 is 0.04-0.15 apart, so the smallest fraction that would is above 1/4.
- **A scorer on a trained flat model** gives a fast mode 0.086 / 0.032 / 0.017 behind the flat model: the
  linear group decision cannot fit the flat model's group probabilities well at small V, better at large V.
- **So the exact mode is not worth its cost.** The two-level product p(group) p(token | group) is a complete,
  exactly normalized distribution over all V tokens; it is what the two-level numbers above measure. When
  something needs every token's probability (distillation from a teacher, rankings), compute it for all tokens
  (one pass over E and the group rows: flat cost, only then) instead of training a second, flat calibration.

### Decoding

Sampling and the loss need no search (level-by-level ancestral sampling matched the exact product distribution in
every run: total variation 0.013-0.054 against the same noise floor from 200k samples). Only the most likely token
(greedy, temperature 0) and exact top-k need one. Two-level: the certified search scores groups in order of
probability and stops when the best token found beats the next group's probability (valid since
p(token) <= p(group)); first 4096 val positions:

| head | V | argmax in top group | certified top-1 within 1 / 3 / 9 groups | mean groups | top-10 within 9 | mean groups (top-10) |
|---|---:|---:|---:|---:|---:|---:|
| two-id | 729 | 0.73 | 0.49 / 0.87 / 1.00 | 2.0 | 0.52 | 9.0 |
| two-id | 6561 | 0.79 | 0.55 / 0.84 / 0.97 | 2.4 | 0.46 | 13.2 |
| two-id | 19683 | 0.77 | 0.45 / 0.88 / 0.96 | 2.6 | 0.56 | 12.2 |
| two-freqbal | 729 | 0.78 | 0.62 / 0.86 / 0.99 | 2.0 | 0.10 | 14.0 |
| two-freqbal | 6561 | 0.89 | 0.84 / 0.94 / 0.97 | 1.8 | 0.02 | 23.3 |
| two-freqbal | 19683 | 0.92 | 0.87 / 0.93 / 0.97 | 2.0 | 0.00 | 27.1 |
| two-brown | 729 | 0.77 | 0.46 / 0.86 / 1.00 | 2.1 | 0.80 | 7.4 |
| two-brown | 6561 | 0.81 | 0.55 / 0.86 / 0.97 | 2.4 | 0.55 | 11.4 |
| two-brown | 19683 | 0.89 | 0.64 / 0.87 / 0.95 | 2.4 | 0.61 | 10.1 |
| two-ctx | 729 | 0.74 | 0.41 / 0.80 / 1.00 | 2.3 | 0.81 | 7.4 |
| two-ctx | 6561 | 0.72 | 0.52 / 0.79 / 0.97 | 2.5 | 0.49 | 11.4 |
| two-ctx | 19683 | 0.74 | 0.49 / 0.81 / 0.96 | 2.6 | 0.42 | 12.5 |

Trees: how often greedy decoding level by level gives the argmax of the full product distribution, and with a beam
of 3 / 9 partial paths per level:

| head | V | greedy = argmax | beam 3 | beam 9 | sampling TV (noise floor) |
|---|---:|---:|---:|---:|---:|
| tree-id | 729 | 0.574 | 0.928 | 0.999 | 0.013 (0.014) |
| tree-id | 6561 | 0.652 | 0.933 | 0.991 | 0.032 (0.033) |
| tree-id | 19683 | 0.720 | 0.952 | 0.991 | 0.054 (0.054) |
| tree-ctx | 729 | 0.551 | 0.924 | 1.000 | 0.014 (0.014) |
| tree-ctx | 6561 | 0.592 | 0.880 | 0.990 | 0.036 (0.037) |
| tree-ctx | 19683 | 0.629 | 0.900 | 0.993 | 0.057 (0.057) |
| tree9-ctx | 729 | 0.580 | 0.955 | 1.000 | 0.015 (0.015) |
| tree9-ctx | 6561 | 0.633 | 0.917 | 0.995 | 0.034 (0.034) |
| tree9-ctx | 19683 | 0.681 | 0.916 | 0.995 | 0.051 (0.052) |

- Two-level greedy (the top group's best token) is the true argmax 72-89% of the time; the certified search
  needs 2.0-2.6 groups on average (at 3^11: ~243 + 2.5 x 729 ≈ 2100 rows, ~1.2% of a flat head) and proves the
  argmax within 3 groups 79-94% of the time. Exact top-10 needs 7-13 groups (frequency-balanced groups 14-23:
  each group then mixes frequent and rare tokens).
- Trees need a beam: greedy is right 55-72% of the time, a beam of 3 88-95%, a beam of 9 99.0-99.9%.

### Depth trend and the extrapolation to 3^11

Gap to the tied flat against the number of trit levels n (least squares on the seed means, 3 points):

| head | gaps at n = 6 / 8 / 9 | slope per level | linear fit at n = 11 |
|---|---|---:|---:|
| mix16-ctx | +0.014 / -0.024 / -0.031 | -0.0157 ± 0.0030 | -0.066 ± 0.011 |
| mix4-ctx | +0.027 / -0.012 / -0.018 | -0.0156 ± 0.0035 | -0.053 ± 0.013 |
| mix64-ctx | +0.007 / -0.021 / -0.035 | -0.0142 ± 0.0000 | -0.064 ± 0.000 |
| scorer-ctx | +0.086 / +0.032 / +0.017 | -0.0236 ± 0.0028 | -0.034 ± 0.010 |
| tree-ctx | -0.028 / -0.079 / -0.106 | -0.0257 ± 0.0005 | -0.156 ± 0.002 |
| tree-id | +0.016 / -0.007 / -0.035 | -0.0161 ± 0.0041 | -0.063 ± 0.014 |
| tree9-ctx | -0.038 / -0.086 / -0.107 | -0.0230 ± 0.0007 | -0.154 ± 0.003 |
| two-brown | +0.044 / +0.003 / -0.022 | -0.0217 ± 0.0012 | -0.064 ± 0.004 |
| two-ctx | +0.011 / -0.026 / -0.036 | -0.0160 ± 0.0023 | -0.070 ± 0.008 |
| two-ctx-Guntied | -0.012 / -0.043 / -0.058 | -0.0154 ± 0.0002 | -0.089 ± 0.001 |
| two-ctx-regroup | +0.057 / +0.036 / +0.000 | -0.0178 ± 0.0063 | -0.028 ± 0.022 |
| two-freqbal | +0.026 / +0.012 / +0.000 | -0.0082 ± 0.0012 | -0.015 ± 0.004 |
| two-id | +0.031 / +0.019 / -0.012 | -0.0133 ± 0.0063 | -0.032 ± 0.023 |
| two-id-Guntied | +0.018 / +0.005 / -0.018 | -0.0111 ± 0.0043 | -0.036 ± 0.015 |

The slope is negative for every factored head (-0.008 to -0.026 per level); with three points and one degree of
freedom the standard errors are far too optimistic, and a trend that levels off past n = 9 fits as well. What
the data support at 3^11: the factored heads' cost does not grow with depth; two-level with context-vector groups
should be at or below the tied flat (between its n = 9 gap, -0.035, and the linear -0.07), well inside the doc's
<= 0.03 bar. The larger caveat is scale: small models, 20 M bytes, one corpus; a flat head that is better trained
may close the gap, which is what the planned 3^10 vs 3^11 run on the real model would show.

### Compute, memory and the streaming flat loss

Head forward + backward over 1024 positions at D = 128 (one CPU core, JAX; `factored_head bench`; temp = XLA's temporary
buffers; measured next to two training runs, so noisy):

| head | rows / position | V = 19683: ms | temp MB | V = 177147: ms | temp MB |
|---|---:|---:|---:|---:|---:|
| flat-dense | 19683 / 177147 | 278 | 81 | 3859 | 1451 |
| flat-stream1 | 19683 / 177147 | 270 | 12 | 2092 | 12 |
| flat-stream3 | 19683 / 177147 | 287 | 12 | 2556 | 12 |
| flat-stream1-thr1e-6 | 19683 / 177147 | 232 | 12 | 2165 | 12 |
| two | 324 / 972 | 188 | 257 | 588 | 770 |
| mixed-1/4 | 5245 / 45259 | 284 | 279 | 1398 | 952 |
| mixed-1/16 | 1554 / 12044 | 215 | 278 | 998 | 951 |
| mixed-1/64 | 632 / 3740 | 205 | 277 | 871 | 950 |
| tree | 27 / 33 | 11 | 26 | 63 | 32 |
| tree9 | 39 / 48 | 12 | 31 | 78 | 40 |

- **Rows per position** are what a kernel pays: at 3^11 flat 177,147, two-level 972 (~0.5%), the tree 33, mixed
  at 1/16 ~12k. At d768 that is 136M vs 0.75M multiply-adds per token (the doc's table).
- **Memory**: the materialized flat loss needs 1.45 GB of temporaries per 1024 positions at 177k (logits and
  their softmax); the streaming loss 12 MB, at any V, and it is faster here (2.1 s vs 3.9 s: the dense softmax
  is memory-bound). Three exact passes cost 22% more than one at 177k.
- **JAX's two-level is gather-bound**: it copies each position's 729 group rows (770 MB at 177k) and is only 3.6x
  faster than the streaming flat head on the CPU, although it touches 180x fewer rows; a kernel that reads the
  group's rows in place (they are contiguous in leaf order) would not copy them. The tree gathers 3 rows per
  level and is 33x faster.

The streaming loss (`flat_nll_stream`, a `jax.custom_vjp`): the forward keeps per position the target's score and
the log-sum-exp (a running max and a rescaled sum over chunks of 2187 rows: one pass); the backward recomputes
each chunk's probabilities, dh = sum_t p_t e_t - e_target, dE_t = p_t h. The three-pass version (pass 1 the max,
pass 2 the sum of exp(s - max) with no rescaling, pass 3 the gradients, each recomputing the scores) is the form
an integer trainer needs; both equal the materialized loss and its gradients to float tolerance (tests, with
chunks that do not divide V). Dropping p_t < thr in the backward changes only the gradients (bounded by the
dropped mass, tested); on trained flat models:

| V | skipped, p < 1e-8 / 1e-6 / 1e-4 | rel. error of dh | rel. error of dE |
|---:|---:|---:|---:|
| 729 | 0.07 / 0.18 / 0.69 | 6.4e-07 / 3.0e-05 / 2.7e-03 | 8.3e-08 / 1.2e-05 / 2.3e-03 |
| 6561 | 0.01 / 0.22 / 0.91 | 7.8e-07 / 5.3e-04 / 4.3e-02 | 1.1e-07 / 6.3e-05 / 6.9e-03 |
| 19683 | 0.01 / 0.34 / 0.97 | 3.7e-06 / 3.5e-03 / 1.1e-01 | 2.7e-07 / 1.6e-04 / 8.3e-03 |

1e-6 skips a fifth to a third of the backward's terms with a relative error in dh of 3e-5 to 4e-3; 1e-4 skips
69-97% at 0.3-11% error. A sparse kernel could skip that work; JAX here computes it densely (the same time).

### Recommendation for 3^11

- **Two-level, 3^5 groups x 3^6 tokens, token rows tied to E**, at ~1k rows per position (~1% of the d768
  model) instead of 177k (~160%).
- **Groups from context vectors of the current model** (the plan's option 1): the averaged hidden state before
  each token, rare tokens leaning on their pieces; balanced recursive 3-way splits.
- **Untied G** (E[t] = R[t] + G[group(t)], G at 0): worth ~0.02 here for 243 x D parameters. Not tied to the group
  scorer.
- **Train two-level only.** No flat positions, no exact mode: use the two-level product as the distribution;
  for greedy decoding the certified search (2-3 groups); for sampling the two softmaxes in turn.
- **Not:** the mixed scheme (its exact mode drifts at every flat fraction tried), a scorer on a flat model, a
  mid-training regroup as implemented, G tied to the group rows, trees with their own rows (parameters).
- **Worth testing next:** a tree (or 9-way tree) with leaf rows tied to E, the best quality here if its
  internal rows alone carry the gain; and the plan's 3^10 vs 3^11 run on the real model.

### Reproduce

```sh
uv pip install jax optax
uv run python -m bytelevel.gutenberg_corpus data/gutenberg/raw data/gutenberg/corpus.txt \
    --list bytelevel/results/factored/gutenberg_books.txt --clone        # check sha256: results/factored/corpus.json
for V in 729 6561 19683; do
  uv run python -m bytelevel.factored_head tokenize --data data/gutenberg/corpus.txt --V $V --out runs/tt/v$V
  uv run python -m bytelevel.factored_grid --V $V --root $PWD/runs/tt --repo $PWD > runs/tt/Makefile.$V
  make -f runs/tt/Makefile.$V -j4 -k && make -f runs/tt/Makefile.$V collect
done
uv run python -m bytelevel.factored_head bench --V 19683 177147 --out bytelevel/results/factored/bench.json
uv run python -m bytelevel.factored_head summary --root bytelevel/results/factored --bench bytelevel/results/factored/bench.json \
    --out bytelevel/results/factored_heads.json
```

Each vocabulary's 22 runs took ~3-4 h on 4 cores (one core per run; the three vocabularies ran on three cloud
machines). Cloud containers are reclaimed when their session sits idle: keep the session busy while runs go.

## RePR: PMI-factorizing patch representations (`bytelevel/repr.py`)

Can a patch representation trained the way RePR trains image tokenizers (Baade et al., *Generative
Representation Learning for Scalable Latent Tokenization*, arXiv:2610.20533) help the byte-patch models, as a
target for the global model or as their tokenizer? **No, at this scale.** As a regression target it is
at best neutral (no better than an untrained encoder's latent), and as the tokenizer it is much worse
than a random encoder's code, in floats and in trits, because it drops patch identity.
Code: `bytelevel/repr.py`; numbers: `bytelevel/repr_results.json`; test: `tests/test_bytelevel_repr.py`.

**The method, adapted.** RePR trains R so that `<R(a), R(b, p) - R(b)> = PMI(a; p | b)` for two masked views
a, b of a datum and a target patch p, with the PMI read off a generative model trained alongside (stop-gradient;
the paper's Algorithm 1 and eq. 15). For images the PMI needs a diffusion ELBO; for text it is exact, a difference
of two cross-entropies. Here:

- **Teacher M:** `exp.py`'s byte model with its global input patches randomly masked (per sequence, a
  visible fraction ~ U[0, 0.5] for view A and U[0, 0.25] for B, then per patch Bernoulli; the paper uses MAR's
  random ratios with 75% / 93.75% minimum masking, text keeps more context). The local model sees only the bytes
  of its own patch, so `log p(patch k | visible patches < k)` comes from the masked global input alone. Trained
  on full, A u B and B views.
- **R:** a causal ternary transformer over masked patch views (no positions, the paper's spatial equivariance)
  with a slot head `out(c_k, q_k)`: `c_k` summarizes the visible patches < k, `q_k` is patch k's content or a
  mask query. Per slot k: `<out(c^A_k, mask), out(c^B_k, p_k) - out(c^B_k, mask)>` regresses
  `log p(p_k | A u B) - log p(p_k | B)`. The paper's timestep weighting has no counterpart (the PMI is exact);
  its bootstrapping is the per-patch increment itself.
- **Students** (`exp.py`'s byte / tritlin model, small config, 8 M bytes):
  - *target*: the global state of slot k (it has read patches < k) also regresses a latent of patch k, before
    the local model decodes its bytes (Latent Forcing's order: latent first). Latents: R's `out(c^full_k, p_k)`
    (`repr`), R's context-free code of patch k (`reprfree`), the same from the untrained R (`rand`, `randfree`),
    or the teacher's own global state after reading patch k (`distill`). Targets standardized per dimension.
  - *input*: the global model reads patch k-1 as R's frozen context-free code (64 floats, or 64 trits:
    sign beyond the per-dimension median |value|) instead of its learned byte embeddings.

**Setup.** HuggingFace and GitHub raw were blocked, so the corpus is `local_corpus.py`'s repo + `/usr/share/doc`
text (10.8 MB, 95/5 split), as in the first run above. Small config (D 128, L 4, d 64, de 32, P 4, ctx 256,
8 KB batches); R: Dr 128, 3 layers, 64-dim output. One teacher, 16 M bytes (1953 steps, ~32 min on 4 cores):
teacher val 1.97 bpb with full context; **R explains 65% of the variance of the PMI targets on held-out text**
(R² 0.654; the untrained R: -0.28), mean PMI 1.27 nats per patch. The loss weight was chosen on seed 9, then
3 seeds (0-2) per row, each with the weight that hurt least there (controls at the same weight). Linux
container, JAX 0.10.2 CPU, ~4-5 min per student run with 4 in parallel.

### Results: val bits per byte, 8 M training bytes (mean ± sd over seeds 0-2)

| student | latent / input | weight | val bpb |
|---|---|---|---|
| byte | none | | **2.324 ± 0.017** |
| byte | target `repr` (R, in context) | 0.03 | 2.335 ± 0.008 |
| byte | target `rand` (untrained R, in context) | 0.03 | 2.324 ± 0.012 |
| byte | target `distill` (teacher's state) | 0.03 | 2.330 ± 0.023 |
| byte | target `reprfree` (R, patch alone) | 0.1 | 2.328 ± 0.011 |
| byte | target `randfree` (untrained R, patch alone) | 0.1 | 2.324 ± 0.017 |
| byte | input: R's code, floats | | 2.900 ± 0.008 |
| byte | input: untrained R's code, floats | | 2.391 ± 0.008 |
| tritlin | none (the fixed 6-trit byte code) | | **2.568 ± 0.015** |
| tritlin | target `repr` | 0.03 | 2.558 ± 0.014 |
| tritlin | input: R's code, trits | | 3.007 ± 0.027 |
| tritlin | input: untrained R's code, trits | | 2.689 ± 0.004 |

Weight selection, seed 9 (byte student; none: 2.318):

| target | 0.03 | 0.1 | 0.3 | 1 | 3 |
|---|---|---|---|---|---|
| `repr` | 2.327 | 2.357 | 2.428 | 2.539 | 2.717 |
| `reprfree` | | 2.330 | 2.390 | 2.452 | |

What R's context-free code keeps (`python -m bytelevel.repr probe`; 10k val patches, 4551 distinct; a
ridge probe from the code to each of the patch's 4 bytes, trained on 40k train patches):

| code | byte accuracy (4 positions) | distinct codes |
|---|---|---|
| byte one-hot (1024 dims) | 0.997-1.000 | 4551 |
| R, 64 floats | 0.34-0.37 | 4551 |
| untrained R, 64 floats | 0.29-0.38 | 4551 |
| R, 64 trits | 0.18-0.26 | **2615** |
| untrained R, 64 trits | 0.51-0.54 | 4551 |

### What it says

- **As a target, nothing.** Every latent costs more the more weight it gets; at the weight that hurts least
  all are within a seed's spread of no target, and the RePR latent is no better than an untrained encoder's
  (2.335 vs 2.324) or than distilling the teacher (2.330). On the tritlin student the -0.010 is inside the seed
  spread too. The in-context latent is nearly predictable from the context the student already reads (val
  error 0.03 of its variance at weight 1), so it mostly asks the global model to re-derive R's context summary.
- **As a tokenizer, much worse than random.** R's code makes the global model's input lossy in the way the paper
  argues representations should be: a PMI factorization keeps what predicts other patches and drops the rest.
  Its float code is still injective but no more linearly decodable than a random encoder's, and its trit code
  merges 43% of distinct patches (2615 codes for 4551), while the untrained R's trit code stays injective and
  twice as decodable. The byte models need the patch exactly (the local model decodes from the global state), so
  the RePR code costs 0.58 bpb over the learned table and 0.51 over the random code; in trits 0.44 over the
  fixed balanced-ternary code and 0.32 over the random trits. The fixed 6-trit code stays the best table-free
  input.
- **The mismatch is the setting, not the PMI fit.** R fits its targets (R² 0.65). The paper's gains are on
  diffusability: a generator first *generates* the RePR latent and then the pixels, and the latent makes that
  first stage easier; nothing in an autoregressive byte model plays that role, since its global state is
  already a learned latent of the next patch, trained end to end on the exact likelihood.

### Round 2: iterative feature prediction (`teacher --prev`)

The paper's largest gain comes from a second round (its section 5.4, Table 1e: FID-10K 30.7 -> 24.7 -> 23.8 over
three rounds): the prediction model predicts the previous round's features instead of the data, and a fresh R
factorizes that PMI. Here M (same masked global model) predicts round-1 R's in-context latent of each patch
(64 dims, standardized to sd 0.5 as the paper's latent normalization) through a **Gaussian head with a learned
per-dimension variance**, so the PMI is a difference of two variance-weighted squared errors, the form of the
paper's eq. 8; the paper uses a diffusion head, so this is the cheap approximation, not its method. Same views,
16 M bytes (12 min). R fits less well than in round 1: **R² 0.52** (untrained -0.20). Students at the round-1
weights, seeds 0-2 (seed 9, none 2.318: `repr` 2.349 at 0.03, 2.410 at 0.1; `reprfree` 2.376 at 0.1, 2.412
at 0.3):

| student | latent / input | weight | round 1 | **round 2** |
|---|---|---|---|---|
| byte | none | | 2.324 ± 0.017 | |
| byte | target `repr` | 0.03 | 2.335 ± 0.008 | 2.349 ± 0.021 |
| byte | target `reprfree` | 0.1 | 2.328 ± 0.011 | 2.362 ± 0.022 |
| byte | input: R's code, floats | | 2.900 ± 0.008 | 3.013 ± 0.002 |
| tritlin | none | | 2.568 ± 0.015 | |
| tritlin | target `repr` | 0.03 | 2.558 ± 0.014 | 2.583 ± 0.023 |
| tritlin | input: R's code, trits | | 3.007 ± 0.027 | 3.366 ± 0.005 |

Round 2's code keeps about as much of a patch in floats (ridge byte accuracy 0.34-0.40, still injective), but its
trit code collapses: **260 distinct codes for 4551 distinct patches** (round 1: 2615). So iterating moves the
code further from the patch, as feature prediction is meant to (it predicts round 1's abstraction of each
patch, not its bytes), and that is the wrong direction for a byte model's tokenizer; as a target it is now
mildly harmful, not neutral. One reservation about the approximation: with a learned variance the Gaussian
density sharpens as M trains (feature nll 37.5 -> 1.85 nats per patch over the run) and the PMI targets grow
with it (mean 5.0 -> 15.2 nats per patch, variance 129 -> 1173), so their scale is set by the most predictable
dimensions; a diffusion head, or a fixed variance, would weight the dimensions differently.

### Caveats

- One teacher, one masking schedule (mine, not the paper's), one R size; small models (1 M params), 8 M bytes,
  a repetitive technical corpus. The teacher saw 2x the student's bytes, each through 3 views plus R (several
  times a student's compute), not counted against the students.
- Iterative feature prediction only to round 2, with a Gaussian head (above). The paper's loss weight (0.005)
  is moot here (R and M share no parameters; its grad clip 0.2 is used); a joint (unfrozen) tokenizer was not
  tried.

### Reproduce

```sh
W='--with jax[cpu] --with optax --with tokenizers'
uv run $W python -m bytelevel.local_corpus corpus.txt
uv run $W python -m bytelevel.repr teacher --data corpus.txt --out teacher.pkl --bytes 16e6
uv run $W python -m bytelevel.repr student --data corpus.txt --out s.json --seed 0          # baseline
uv run $W python -m bytelevel.repr student --data corpus.txt --out s.json --teacher teacher.pkl --target repr --lam 0.03
uv run $W python -m bytelevel.repr student --data corpus.txt --out s.json --teacher teacher.pkl --variant tritlin --input reprtrit
uv run $W python -m bytelevel.repr probe --data corpus.txt --out /dev/null --teacher teacher.pkl
uv run $W python -m bytelevel.repr teacher --prev teacher.pkl --data corpus.txt --out teacher2.pkl --bytes 16e6  # round 2
```

## Where chunks should end: learned, frozen, entropy, fixed (`bytelevel/hnet.py`)

A small replication of the ablations in Cartesia's H-Net posts ("From Tokens to Bytes", parts I and II, Oct 2026):
does a byte model do better when its chunk boundaries are learned end to end (H-Net) than when they come from a
proxy model's next-byte entropy (BLT-like), from another H-Net's router (frozen), or every N bytes? And how much
does BPE's pretokenization regex matter? Code: `bytelevel/hnet.py`; corpus: `bytelevel/mix_corpus.py`; test:
`tests/test_hnet.py` (every mode is causal); results: `bytelevel/results/hnet/`.

**Short answer.** At ~1 M parameters and 16 MB of training bytes:

- **Boundary quality matters, and in the same order as Cartesia's Table 2.** With the architecture fixed and the
  compression matched (~3.5 bytes per chunk): learned 3.054, frozen 3.084, entropy 3.163 bits per byte (3 seeds
  each, sd <= 0.025). Fixed 4-byte chunks give 3.275, and fixed 3-byte chunks, with 10% *more* compute per byte
  than the learned models (17% more in the main network), still 3.214: the learned boundaries' gain is not their
  compute.
- **End to end vs frozen is a small gap** (0.030 bits per byte, about one learned-seed sd; learned's seeds also
  differ in chunk rate, 3.29-3.52 bytes per chunk). As in the posts, the evidence that *learned* boundaries help
  is strong; the evidence that learning them *inside* the model adds more than good frozen ones is weak.
- **The learned router rediscovers pretokenization.** Its chunks start at word and identifier starts, whole
  identifiers (`__init__`, `sd_conflict`, in tern too, which it never saw) are one chunk, and each space is a
  chunk of its own; entropy chunks cut inside words wherever the proxy is unsure (`o|b|j`, `c|e|l|l`).
- **Pretokenization is worth more than 2x compute for BPE.** BPE without the GPT-2 regex compresses 11% more
  (3.67 vs 3.31 bytes per token) and is 0.18 bits per byte worse (2.213 vs 2.034); BPE at half its training
  (2.167 at step 1000 of 2014) already beats BPE-NP's final loss. Cartesia's "compression is not compute
  efficiency" holds here.
- **But at this scale chunking does not pay.** An isotropic byte transformer at matched compute (2 layers, d128 over
  every byte: 1.13 MFLOP/byte vs 0.88-0.98 used by the chunked models) gets 2.926, better than every chunked
  model, and BPE (2.034) is far ahead of all byte models, in domain and on unseen code. Cartesia's ladders start
  at ~10^18 training FLOPs; these runs are ~4 x 10^13.

### Setup

Every byte model is one 1-stage hierarchy (Hwang et al. 2025) with ternary (BitNet b1.58) blocks: byte embedding +
learned positions, an encoder of 1 causal block (d 64, 2 heads), a chunker that keeps the encoder states at chunk
starts, a main network of 4 blocks (D 128, 4 heads) over M = 1.5 T / N = 192 chunk slots, a dechunker that hands
each byte the main output of its chunk, a residual from the encoder, a 1-block decoder (d 64) and a 256-way
softmax; 1.02 M parameters. Only the boundaries differ:

| mode | chunk starts | bytes / chunk (val) |
|---|---|---|
| `learned` | H-Net's router: p_t = (1 - cos(W_q x_t, W_k x_{t-1})) / 2 >= 1/2, EMA dechunking at rate p, straight-through confidence, ratio loss (alpha 0.25, target N = 4) | 3.29-3.52 |
| `frozen` | the router of a separately trained `learned` model (the seed-100 run), fixed | 3.51 |
| `entropy` | the next-byte entropy of a separately trained `iso` model above a threshold, set on the training bytes to the frozen set's rate (3.58) | 3.45 |
| `fixed` / `fixed3` | every 4 / 3 bytes | 4.00 / 2.99 |

Both proxies are trained with the same budget as the models and their FLOPs are not counted (generous to them, as
in Cartesia's Table 2); their boundaries are computed once over the corpus in 512-byte windows with at least 128
bytes of context. References: `iso`, an isotropic byte transformer (2 blocks, d 128, 0.53 M parameters);
`tok` / `toknp`, BPE (V 4096, byte-level, trained on the training bytes) with / without the GPT-2 pretokenization
regex, the main network (D 128, 4 blocks, tied embedding) over ~512 bytes of tokens.

All runs: 512-byte context, 8 KB batches, 16 MB of training bytes (~2000 steps, 0.67 epoch), AdamW 2e-3 with
warmup and cosine decay, one CPU core each (~35 min a run). The ratio loss at Cartesia's alpha = 0.03 let the router
drift to 2.9 bytes per chunk and falling, so the grid uses 0.25 (the alpha 0.03 log is kept as
`learned_s100_alpha003.log`).

**Corpus.** `bytelevel/mix_corpus.py`: 16.8 MB of wikitext-103 articles and 8.4 MB of the Python 3.12 standard
library (no tests), shuffled by document; the last 5% (1.26 MB, both kinds) is the in-domain val set. Out of
domain: 1 MB of the repo's `.tern` files (a language no model or tokenizer here saw) and 512 KB of its C runtimes.

### Results: bits per byte (mean ± sd over seeds; lower is better)

| mode | seeds | val | tern (OOD) | C (OOD) | bytes / chunk: val, tern | fwd MFLOP / byte used |
|---|---|---|---|---|---|---|
| `learned` | 3 | **3.054 ± 0.025** | 3.951 ± 0.042 | 4.469 ± 0.025 | 3.44, 3.16 | 0.89 |
| `frozen` | 3 | 3.084 ± 0.004 | **3.915 ± 0.011** | 4.473 ± 0.009 | 3.51, 3.07 | 0.88 |
| `entropy` | 3 | 3.163 ± 0.004 | 4.062 ± 0.010 | 4.544 ± 0.023 | 3.45, 2.16 asked (2.69 after the slot cap) | 0.89 (more on OOD) |
| `fixed3` | 2 | 3.214 ± 0.007 | 3.984 ± 0.012 | 4.490 ± 0.009 | 2.99, 2.99 | 0.98 |
| `fixed` | 3 | 3.275 ± 0.009 | 4.008 ± 0.008 | 4.514 ± 0.024 | 4.00, 4.00 | 0.82 |
| `iso` | 2 | 2.926 ± 0.004 | 3.835 ± 0.033 | 4.382 ± 0.026 | (every byte) | 1.13 |
| `tok` | 2 | **2.034 ± 0.001** | **3.333 ± 0.001** | **3.853 ± 0.020** | 3.31 bytes / token | 0.85 |
| `toknp` | 2 | 2.213 ± 0.009 | 3.498 ± 0.011 | 4.013 ± 0.021 | 3.67 bytes / token | 0.76 |

"Used" FLOPs count the main network at the chunk rate each model actually draws on val (the main network computes
all 192 slots, 1.06 MFLOP / byte for N = 4, 1.32 for `fixed3`).

Chunk starts (`|`) on held-out text, the frozen router vs the entropy proxy (`⏎` a newline):

```
frozen   The| game| |is| |the| |stand| |@|-@ |alone| |se|quel| |to| Defense| |of| |the| Ancients|
entropy  The |ga|me |is |the |stand |@-@ |a|lo|ne |se|quel |to |De|fense |of |the |A|nci|ents |
frozen   |def| |__|lt__|(|self|, |other|)|:⏎        |try|:⏎            |return| |self|.obj| < |other|.obj|
entropy  def |_|_|lt_|_(self, |o|t|her|):⏎        try:⏎            return |self.o|bj |< |o|t|h|er|.|o|b|j|
frozen   fn| |sd_conflict|(|g|: list|[int|]|, |cell|: |int|, |v|: |int|)| -|> |str| |{     (tern: unseen)
entropy  fn sd_|con|flict|(|g|: |lis|t|[|in|t|], |ce|l|l|: |in|t|, |v: |in|t|) |-> |s|t|r |{
```

### What it says

- **On unseen code the content-based boundaries spend more chunks.** The routers split tern at ~3.1 bytes per
  chunk vs ~3.5 in domain (a small version of the posts' adaptive chunking). The entropy proxy, uncertain on code it
  never saw, asks for 2.2 (tern) and 2.0 (C): more than the 192 slots hold, so 19.5% (tern) and 26% (C) of its
  chunk starts merge into each window's last slot (1.4% on val; under 1.5% for the routers). Its OOD numbers are
  therefore capped, not a clean comparison. Frozen beats learned on tern (3.915 vs 3.951, within learned's spread),
  and both beat fixed chunks there.
- **Byte models transfer better, in the sense of Part II, but nowhere near enough.** The tern - val gap is 0.73-0.91
  bits per byte for the byte models and 1.29-1.30 for both BPE models; but no byte model reaches BPE's val loss,
  so the loss-to-loss curves do not overlap and the posts' comparison at equal val loss cannot be made here. In
  absolute terms BPE is better on tern than the best byte model (3.33 vs 3.84).
- **What it means for the project.** At the scales this repo trains (a few M to ~100 M parameters), BPE with
  pretokenization stays the right input. If bytes are revisited at larger scale, use content-based boundaries
  (an H-Net router, or boundaries frozen from one) rather than fixed patches (MEGABYTE, the earlier sections) or
  entropy patches (BLT): at matched compression they were 0.08-0.11 bits per byte better than entropy chunks here,
  and 0.13-0.22 better than fixed ones (at 3 or 4 bytes).

### Caveats

- Tiny models (~1 M parameters), short training (0.67 epoch of 24 MB), one size: no scaling laws, so no compute
  multipliers. Two or three seeds per mode.
- The learned router's rate is not pinned: 3.29-3.52 bytes per chunk across seeds, so `learned` spends up to 7% more
  main-network compute than `frozen` / `entropy`; its seed with the most chunks is its best (3.032).
- The proxies (one `iso`, one `learned` run) are as large as the models and trained as long, and their cost is not
  counted; Cartesia's proxies had 1/sqrt(10) of the budget.
- No downstream evals: OOD bits per byte on whole windows stand in for them (so no prompt-boundary effects).
- Python's standard library in training vs tern / C out of domain: unseen languages, but the tern files are all
  from one repository.

### Reproduce

```sh
W='--with jax[cpu] --with optax --with tokenizers --with pyarrow'
curl -L -o wt103.parquet https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/train-00000-of-00002.parquet
uv run $W python -m bytelevel.mix_corpus wt103.parquet hn          # hn/mix.txt, hn/ood_tern.txt, hn/ood_c.txt
H="--data hn/mix.txt --ood hn/ood_tern.txt hn/ood_c.txt --bytes 16e6"
uv run $W python -m bytelevel.hnet train iso $H --seed 100 --out iso.json --save iso.pkl
uv run $W python -m bytelevel.hnet train learned $H --alpha 0.25 --seed 100 --out l100.json --save l100.pkl
uv run $W python -m bytelevel.hnet bounds --model l100.pkl --data hn/mix.txt --ood hn/ood_tern.txt hn/ood_c.txt --out frozen.npz
uv run $W python -m bytelevel.hnet bounds --model iso.pkl --data hn/mix.txt --ood hn/ood_tern.txt hn/ood_c.txt --out entropy.npz --bpc 3.585
for s in 0 1 2; do
  uv run $W python -m bytelevel.hnet train learned $H --alpha 0.25 --seed $s --out learned_s$s.json
  uv run $W python -m bytelevel.hnet train frozen $H --bounds frozen.npz --seed $s --out frozen_s$s.json
  uv run $W python -m bytelevel.hnet train entropy $H --bounds entropy.npz --seed $s --out entropy_s$s.json
  uv run $W python -m bytelevel.hnet train fixed $H --seed $s --out fixed_s$s.json   # --cfg '{"N": 3}': fixed3
done
uv run $W python -m bytelevel.hnet train tok $H --out tok.json      # toknp: BPE without the pretokenization regex
```
(The grid ran `learned` seeds 0, 1 and 100; seed 100 is also the frozen proxy.)
