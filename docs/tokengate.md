# TokenGate on the integer hybrid: skimming the context above an early layer (no training)

[TokenGate](https://github.com/token-gate-llms/TokenGate) (token-gated language models) adds a gate at an early layer
L that scores each token of a marked document, keeps the top K, and runs the layers above L on those K tokens only
(the instructions, the question and the answer are never pruned). The pruned tokens get no compute and no KV cache
above L, so prefill time and memory shrink. The kept tokens' scores also go into the attention logits above L as a
per-key bias, which gives the non-differentiable top-K a gradient, so the gate trains end to end with next-token loss
(frozen backbone + a q/v LoRA; Qwen3-1.7B, L = 1). They report up to 11× faster prefill at 32k tokens with no accuracy
loss on needle-in-a-haystack, BioDEX, RepoBench, 2Wiki and Multi-News.

Their code (PyTorch / CUDA, Qwen-specific, FlashAttention / FlexAttention kernels) does not run on this model. The
question here is the one to settle before porting it: how much does the integer hybrid lose when the layers above an
early layer see only K of the document's tokens, and which tokens should they be?

**Status: measured, small (24 windows of one corpus, one checkpoint, T = 2048, G = 1 and 3, no training).**

## Setup

`scripts/research/tokengate.py`, the spec's exact integer forward (as `scripts/research/ctxlen.py`), numpy CPU.

- Checkpoint `base-v3/step_268556` (the d768 12-layer mix model of [long_context.md](long_context.md); YaRN tables at
  T = 2048).
- Text: the 14 Gutenberg validation books (the `next-small` set's `valid_gutenberg.bin`, decoded and re-tokenized with
  the checkpoint's tokenizer; `--text` reads a text file instead, by default data/mix/text/gutenberg.valid.txt).
  Evaluation windows come from the first 70 % of each book, the learned gate's fitting windows (32) from the last 30 %.
- A window of 2048 tokens: the document is positions 0–1535 and the suffix 1536–2047, which is never pruned. The
  loss is measured on the suffix's 512 next-token predictions.
- Layers 0..G run on all 2048 rows. Above G the rows are the K kept document tokens plus the suffix, at their
  original RoPE positions, as TokenGate's phase 2. Position 0 is always kept (an attention sink) and counts in K.
- Selections:
  - **recent:** the last K document tokens.
  - **random:** K uniform document tokens.
  - **attn:** top K by the attention mass the suffix's queries put on each document token at layer G, summed over
    heads (training-free, query-aware).
  - **oracle:** the same mass, but summed over layers G+1..11 of the full forward. A gate can't compute this before
    those layers run; it is what a gate distilled from attention would imitate.
  - **gate:** a learned per-token gate. A ridge regression from layer G's rms-normalized state plus the token's
    distance to the suffix, fitted onto log(1 + oracle mass). It is query-agnostic: one score per document token.
  - **gatec:** the same gate without the distance features (content only).
  - K = 0 drops the whole document above G.

## Results

G = 1, 24 windows. Full context gives 3.546 nats on the suffix; dropping the document above layer 1 gives 3.750
(+0.204). "Kept" is the share of that gain that survives pruning; "overlap" is the share of the selection that is
also in the oracle's top K.

| selection | K = 64: Δ | kept | overlap | K = 256: Δ | kept | overlap | K = 512: Δ | kept | overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| recent | **+0.102** | **50 %** | 44 % | **+0.057** | **72 %** | 60 % | **+0.032** | **84 %** | 62 % |
| random | +0.171 | 16 % | 5 % | +0.147 | 28 % | 16 % | +0.134 | 34 % | 33 % |
| attn (layer 1) | +0.130 | 36 % | 51 % | +0.078 | 62 % | 64 % | +0.053 | 74 % | 70 % |
| oracle (layers 2–11) | +0.134 | 34 % | 100 % | +0.076 | 63 % | 100 % | +0.045 | 78 % | 100 % |
| gate | +0.116 | 43 % | 58 % | +0.083 | 59 % | 72 % | +0.069 | 66 % | 76 % |
| gatec (content only) | +0.203 | 0 % | 26 % | +0.154 | 24 % | 43 % | +0.115 | 44 % | 56 % |

Paired standard errors of Δ: ±0.010–0.015 nats. The gate's fit: r = 0.84 with log(1 + oracle mass) on the fitting
windows.

G = 3 (same windows):

Full context 3.546; dropping the document above layer 3 gives 3.814 (+0.267). Gate fit as at G = 1, on layer 3's
states.

| selection | K = 64: Δ | kept | overlap | K = 256: Δ | kept | overlap | K = 512: Δ | kept | overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| recent | **+0.114** | **57 %** | 39 % | +0.064 | 76 % | 56 % | +0.036 | 87 % | 59 % |
| random | +0.165 | 38 % | 4 % | +0.126 | 53 % | 16 % | +0.095 | 65 % | 34 % |
| attn (layer 3) | +0.121 | 55 % | 40 % | +0.084 | 69 % | 53 % | +0.058 | 78 % | 61 % |
| oracle (layers 4–11) | +0.132 | 51 % | 100 % | **+0.060** | **77 %** | 100 % | **+0.030** | **89 %** | 100 % |
| gate | +0.118 | 56 % | 58 % | +0.078 | 71 % | 74 % | +0.050 | 81 % | 78 % |
| gatec (content only) | +0.150 | 44 % | 45 % | +0.102 | 62 % | 59 % | +0.067 | 75 % | 68 % |

At G = 3 the row-linear share is 52 / 58 / 67 % for K = 64 / 256 / 512.

How many rows the layers above G process, as a share of a full prefill's row-linear work (projections, FFN):
(G + 1 + (11 − G) (K + 512) / 2048) / 12. At G = 1 that is 40 / 48 / 58 % for K = 64 / 256 / 512. Attention's cost
grows with the square of the rows, so it shrinks more.

## What it says

- **The model tolerates skimming.** Keeping 17 % of the document above layer 1 (K = 256) costs 0.057 nats on the
  suffix and keeps 72 % of what the document was worth. That halves the row-linear work of a prefill.
- **Recency is the selection to beat, and attention does not beat it.** On book text the useful context is mostly
  nearby. At G = 1 selecting by attention mass is worse than recency at every K, even the oracle mass of the upper
  layers that actually read the document; at G = 3 the oracle only ties recency (+0.060 vs +0.064 at K = 256, +0.030
  vs +0.036 at 512, within the errors) and is worse at K = 64. Mass is not the same as importance to the loss. A gate
  distilled from attention matches the oracle well (r = 0.84) and inherits that limit: it lands between attn and
  recency, behind recency at every K and G. Content alone (gatec) is near random at G = 1 and better at G = 3, where
  the token's state carries more context, but still behind recency.
- **A later gate layer costs compute and buys little**: G = 3 loses less with no document at all (the first four
  layers read it), but the pruned arms' losses are about the same as at G = 1, and the upper layers' work is 58 %
  instead of 48 % at K = 256.
- **So a TokenGate port would need TokenGate's end-to-end training**: the gate trained on the next-token loss through
  the attention bias, not imitating attention. On language-model loss alone it would also have to beat a sliding
  window plus a sink, which is far cheaper to build (the local / global attention of
  [long_context_phase.md](long_context_phase.md) already is one).
- **Where a gate could win is retrieval**, where the needed token is far away and recency fails: TokenGate's tasks.
  This checkpoint can't show it, because it retrieves nothing even with the full context (passkey 0.00 at 512–4096
  positions, [long_context.md](long_context.md) "Retrieval"). The test belongs after `runs/next6`'s long-context
  phase with its passkey / MQAR / bookqa documents: if that model retrieves at 4k, rerun this probe on recall prompts
  (document = the haystack, suffix = the question) and see whether any selection keeps the answer at small K.
- Speed in practice: the decoder prefills one decode step per prompt token, so the row savings turn into time only
  with a batched prefill (in progress, [long_context.md](long_context.md) "Speed").

## Porting TokenGate, if the retrieval test says yes

- Gate: a copy of layer G's triadic FFN plus one readout row, all integer.
- Per-key bias on the attention scores above G before the integer softmax: forward and backward kernels in
  `examples/hybrid_int_kernels.tern` and the spec; its gradient is the column sum of dS.
- Explicit positions for the kept rows in RoPE (this probe passes `tq[pos]`; the kernels assume position = row).
- Training: random K per step, frozen backbone (`freeze=`), the gate (and perhaps layer G+1's attention) trained.
- The decoder and the chat engine: a document marker in the prompt, top-K after layer G in prefill.

## Reproducing

```sh
P="uv run python scripts/research/tokengate.py"; CK=runs/mix-d768-l12-v3-decay100m/step_268556
for i in 0 1 2 3; do $P fit  $CK --T 2048 --Q 512 --G 1 --n 32 --shard $i/4 --out runs/tokengate & done; wait
for i in 0 1 2 3; do $P eval $CK --T 2048 --Q 512 --G 1 --n 24 --K 0,64,256,512 --shard $i/4 --out runs/tokengate & done; wait
$P report --out runs/tokengate --T 2048 --Q 512 --G 1
```

The measured numbers used `--npz` with the next-small validation books re-tokenized (the data/mix text file gives
other windows). One evaluation window takes ~6 min on one core (20 arms); the fit ~40 s per window.
