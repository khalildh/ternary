# Design choices for the next pretraining

Changes that would alter the model's function, so they cannot be retrofitted bit for bit onto the current
checkpoints (runs/mix-d768-l12-v3-*), but that measurements so far say are worth deciding before the next pretraining
run. Each entry: the idea, the evidence, the cost, and how to test it. Add to it as results come in.

## Base-2 integer softmax exponent (exact single-pass attention)

The attention's integer softmax (tern/intref_hybrid.py `probs`) computes e_j = iexp(S_j − max) and rounds each
probability as p_j = round(e_j · 2^15 / Σ e). An online, single-pass ("FlashAttention") version keeps a running max
and rescales the running sums when the max grows; with iexp that rescale is not exact (iexp(a) · iexp(b) ≠ iexp(a + b)
after rounding), so today the exact streaming version has to recompute the scores in three passes (max, sum, output;
the decoder's `attn=recompute` work). With a **base-2 exponent and scores rounded to integers in the log₂ domain**,
e_j = 2^(S_j − max) for integer S_j, and the online rescale by 2^(m_old − m_new) is an exact bit shift: single-pass
attention with no stored scores becomes bit-exact, in inference and in training (forward without storing the
probabilities, backward recomputing them exactly).

- Evidence: at long context the attention's cost is the softmax and the score buffer, not q·k (batched prefill at
  8000 tokens: attention ≈ 2.7 of 3.5 s, mostly the softmax passes and score traffic; docs/integer_hybrid.md
  "Batched prefill").
- Cost: a coarser exponent (scores quantized to integer log₂ steps, or a fixed number of fractional bits whose table
  multiplications would again need care); needs training from scratch or a fine-tune; the temperature the model can
  express changes.
- Test: train d192 / d384 (the matched-float settings of docs/integer_hybrid.md) with base-2 integer scores against
  the current softmax at 10M tokens; then the streaming kernel's speed.

## Two-trit queries

Quantizing q per head vector like K (levels −4..4) costs 0.002–0.008 nats untrained (docs/integer_hybrid.md "Trit
queries"); trained in, likely ~0. Makes every score a small-int dot product (cheap recomputation, int8 / packed
kernels, multiplication-light hardware). Pure ternary q costs 0.46–1.02 nats untrained: worth a trained test.

## Softmax-free attention (sigmoid, ReLU / T)

Sigmoid attention (Ramapuram et al. 2024) and ReLU / sequence-length attention (Wortsman et al. 2023) match softmax
when trained in and need no row-wide max / sum, so they stream without recomputation; ReLU / T with T a power of two
is a comparison and a shift. Not a drop-in for trained softmax weights. Test like the base-2 exponent.

## Context length

YaRN extends the current model to 8× its 1024-token window without training at +0.02 / +0.06 / +0.10 nats short
range at 2× / 4× / 8× (docs/long_context.md). Pretraining with a longer window (or a final phase at 4k–8k) would
remove the short-range cost; it needs the training backward's T ≤ 1024 bound lifted (Cfg; the dK̂ sum) and an
attention that does not store T² probabilities (above).

## A trit vocabulary table (embedding / tied head)

Factoring E (32768 x 768, tied input embedding and output head) as a trit code (V x R) times a small R x D matrix
would cut the export by ~20 MB and the decoder's weight reads by ~15-18 % per token. Post hoc it does not work on the
current model (runs/mix-d768-l12-v3-decay100m/step_268556, E's energy at rank 128 / 256 / 384 / 512: 0.68 / 0.78 /
0.85 / 0.91; requantized to int8 rows, held-out loss on data/mix, 2.8129 unedited): float rank 512 3.19, float rank
384 3.49, trit code rank 512 7.04, trit code rank 384 7.55 (the requantization alone 2.8132). The byte-level study
where a rank-128 trit table cost ~0.03 bits / byte had a vocabulary of ~256 (rank ≈ vocabulary); at 32k the rank is
the bottleneck. So a trit E has to be trained from the start (latent-free, frac F = 5), probably at a higher rank;
test at d192 / d384 against the int8 table first.

## A matched float baseline

Not a model change but the comparison a paper needs (docs/prior_art.md): the d768 architecture, data and token count
trained in float, to put a number on the integer training's cost at this scale (d192 / d384 matched runs exist).
