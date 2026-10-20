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
