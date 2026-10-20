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
