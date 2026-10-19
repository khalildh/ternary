# Tokens vs byte patches vs trit-coded bytes (bits per byte)

The tokenizer question: should a ternary-weight LM read BPE tokens, raw bytes (in patches, MEGABYTE
style), or bytes written as their 6-trit balanced-ternary code? `bytelevel/exp.py` trains each
variant with BitNet b1.58 weights (absmean ternary, int8 absmax activations, straight-through) in
JAX on CPU and scores **bits per byte** on a held-out tail, so tokenizations are comparable.

| variant | input | output |
|---|---|---|
| `tok` | BPE (V = 4096, trained on the train split), tied float embedding | V-way softmax |
| `byte` | patches of P = 4 bytes, byte embedding table (global + local model) | 256-way softmax |
| `tritin` | as `byte`, but each byte enters as its 6 trits through a small MLP (no table) | 256-way softmax |
| `trit` | trit input | six sequential 3-way choices (balanced trits of b - 128) |
| `trit2` | trit input | six 3-way choices through a deeper head that sees the trit prefix |
| `tritlin` | trit input through a purely linear encoder | 256-way softmax (not run here) |

All variants share the same global transformer (D, L layers); byte variants add a local
transformer (d, Ll layers) over the P bytes of a patch. The global model sees P = 4 bytes per
position; BPE averages 3.55 bytes per token on this corpus, so both global models run over about
the same number of positions per byte.

## Metric

bpb = (sum over scored units of -ln p) / ln 2 / (bytes those units cover).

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

## Fixes made before running (commit ee95d74)

- valid UTF-8 text is BPE-tokenized as itself; it went through latin-1 before, which made every
  non-ASCII byte two byte-level base symbols (a small handicap for `tok`);
- the 95% train/val cut moves to a UTF-8 character boundary;
- exact bpb denominator for `tok` (above);
- `--cfg` (JSON config overrides), `--ctx`, `--log_every`, `--eval_every`, to run below the
  default scale. The defaults are unchanged.

The code itself was otherwise correct: causality of the global (patch k sees patches < k) and local
(byte i sees bytes < i of its patch plus the global state) models checks out, the trit code is
balanced ternary of b - 128 (tested), and `tests/test_bytelevel.py` passes.

## Run (2026-10-19, Linux x86-64 cloud container, JAX 0.11.2 CPU)

No Apple Silicon and no `data/`; HuggingFace was not reachable, so the corpus is **wikitext-2
(raw text of the pytorch/examples copy: train + valid + test concatenated, 13.2 MB, 95/5 split
= 12.5 MB train / 659 KB val)**. The machine was shared with 7 other agents (load average 20-28 on
4 cores), so each run got well under one core.

Config (`--cfg '{"D":128,"d":64,"de":32}' --ctx 256 --batch_bytes 8192`): global D = 128, L = 4,
H = 4; local d = 64, Ll = 2; byte embedding de = 32; P = 4; V = 4096; AdamW lr 2e-3, cosine,
4 M training bytes (0.32 epoch, 488 steps of 8 KB) for the main grid; one 12 M-byte (~1 epoch)
run each of `tok` and `byte`. Same bytes seen, same context in bytes, same optimizer for all.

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
- **Trit-coded input is nearly free**: replacing the byte table by the 6-trit code through a small
  ternary MLP costs 0.17 bpb at 4 MB and 0.09 at 12 MB, shrinking with training. A
  table-free, all-ternary byte front end is viable if bytes are ever used.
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
for s in 0 1 2; do for v in tok byte tritin; do
  uv run --with "jax[cpu]" --with optax --with tokenizers python -m bytelevel.exp $v \
    --data runs/bytelevel/ts210m.txt --bytes 200e6 --seed $s --eval_every 2000 \
    --out runs/bytelevel/${v}_s$s.json > runs/bytelevel/${v}_s$s.log
done; done
```

Then, if `byte` / `tritin` close the gap, repeat at `--cfg '{"D":512,"L":8,"H":8,"d":256,"de":128}'`
to look for the crossover; `trit` / `trit2` are not worth more compute.
