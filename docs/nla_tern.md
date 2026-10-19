# A natural language autoencoder in tern

**Status: provisional** — verified only in the interpreter on tiny random hybrids; the SFT / RL runs on a trained hybrid (the Commands below) and the compiled run have not been done, and the cost section is extrapolated. See [research_status.md](research_status.md).

`examples/nla.tern` trains a natural language autoencoder (NLA; Anthropic 2026,
https://transformer-circuits.pub/2026/nla/) of one of this repo's float hybrids in **one tern process**, on the path
of `examples/grpo.tern` (docs/chat.md "RL on bAbI"). Python (`phase0/nla_prep.py`) prepares the input, exports the
trained weights and loads them. Two Python versions live on other branches: `chat/nla.py` (NLA-lite, a prompted
Claude verbalizer with a numpy reconstructor) and `chat/nla_train.py` (an MLX trainer with a separate Qwen reader).
This one follows their contract, and the reader is the target model itself, as in the paper.

## Design

- **Target.** a = the residual after layer L at position t (hybrid_model.tern's `X[L + 1]` row t), in real units.
  The model is a hybrid that `examples/attn_model.tern` / `hybrid_model.tern` run: a tern run
  (`examples/hybrid_train.tern`, `RUN/cfg.npy` + flat `params.npy`, no MLX needed), or a `triadic/train_memory.py`
  run (flattening it needs MLX). The chat inspector's numpy references cover only the integer models (it has no trace
  for attention runs), so prep computes a with `phase0/nla_prep.py forward`. That function is a float64 numpy
  transcription of hybrid_model.tern's forward, and it matches tern's logits to float32 rounding
  (tests/test_nla_tern.py). Targets are normalized, z = (a − mean) / std, with the layer's stats: `chat.nla.load_stats`
  when NLA-lite is installed, else the training targets' own stats (std floored at 1e-3 of its mean).
- **AV (activation verbalizer).** The reader's flat parameters P (grpo.tern's layout) plus a linear adapter
  W (k·D × (Dt + 1)), whose last column is the bias. It maps z to k soft tokens s · W [z, 1], with
  s = the RMS of the reader's token embeddings and W initialized N(0, 1/Dt), so the soft tokens start at the size of
  real embeddings. These rows replace the input rows of k placeholder positions in a fixed chat prompt,
  `<bos>User: Describe this activation: ⟨k soft tokens⟩\nAssistant:`. This happens in the training forward and
  in the sampler's prefill alike. The AV writes the explanation after `Assistant:` and stops at `<|endoftext|>`.
- **AR (activation reconstructor).** A reader reads `<bos>` + the explanation. Its final normed hidden states
  (`HF`), averaged over the explanation's tokens, give h. A linear head Wh (Dt × (D + 1)) maps [h, 1] to ẑ, trained
  with MSE on z. Before any training the head is set to the closed-form ridge regression on the pooled features of the
  warm-start explanations (`ridge=0.01` × the mean diagonal of FᵀF, bias unpenalized, solved by Cholesky in tern).
  The MLX agent found that the AR doesn't learn without this.
- **What is shared or frozen.** The AV's reader and adapter train. The AR's reader is a **frozen copy of the original
  reader**: a LoRA-free first version, where only the head trains. `ar_reader=1` trains that copy too, through
  `hybrid_model.tern backward_h`, which takes the gradient of the hidden state instead of the logits. The AV and AR
  never share trained weights: the AV moves in SFT and RL while the AR's reader stays the original.
- **FVE** (the contract): 1 − Σ|a − â|² / Σ|a − mean|², computed in tern on normalized vectors as
  1 − Σ std²(z − ẑ)² / Σ std² z². Summed over rows for a set, per row for a reward.

### Training

- `nla sft DIR OUT`: AV cross-entropy on the warm-start explanation's tokens and the stop token, given the soft
  tokens (mean over those tokens); AR MSE on the same texts. Both use finetune_chat.py's AdamW (bias correction,
  clip 1.0), `lr=1e-4` for the AV and `ar_lr=1e-3` for the head. Warm-start texts come from `<model dir>/nla/explanations.jsonl`
  (NLA-lite's records of the layer, one per context: source "claude" first, then the highest fve), else a logit-lens
  template ("The current token is 'x' after 'y'. At this layer the state already predicts 'a', 'b', 'c' as the
  next token.").
- `nla rl DIR OUT`: GRPO on the AV, starting from `OUT/sft_*`.
  - **Sampling.** Per iteration, `batch=8` activations × `group=6` samples. Each activation's prompt is prefilled
    once with its soft tokens (`attn_model forward_with`), forked into slots and decoded together with
    `step_slots`. The model runs on views of the AV's flat parameters, so updates show through, exactly as in grpo.tern.
  - **Reward.** clip(FVE, −1, 1) − `len_pen` · tokens / `max_new` − `beta` · KL, where FVE is the AR's
    reconstruction from the sample and KL is the k1 estimate Σ_t log p − log p_ref to the frozen SFT AV (a second
    copy of the AV vector: reader and adapter). The token count includes the stop token. Defaults: `len_pen=0.05`,
    `beta=0.02`.
  - **Advantage.** (r − group mean) / (group std + 1e-6), and 0 for a group of equal rewards (chat/nla_train.py
    `grpo_advantages`). Groups whose advantages are all 0 are skipped.
  - **Step.** The gradient of (1/R) Σ A Σ_reply −log p on the AV's reader and adapter: hybrid_model.tern's
    weighted loss with the soft-token override. The adapter's gradient is s · Σ dX[placeholder rows] ⊗ [z, 1].
    This is **on-policy with one step per sampled batch**, as grpo.tern is, so the PPO ratio is 1 and the MLX
    trainer's clipping (`--clip 0.2`, `--ppo-epochs 1`) never acts: the gradients are the same. Multiple epochs
    per batch (and with them the ratio and clipping) are not implemented.
  - **AR.** It regresses on the sampled explanations every `ar_every=2` iterations at `ar_lr=1e-4`, unless `freeze_ar=1`.
- `nla eval DIR OUT`: held-out round-trip FVE (greedy, and `samples=2` at temperature 1) against the mean
  (FVE 0 by definition) and against the AR on the warm-start explanations and on the logit-lens templates;
  `OUT/<stage>_eval.txt`. `nla explain DIR OUT idx ...` prints the explanations of some activations with their FVE.

Options are `key=value` as in grpo.tern: `iters minutes lr ar_lr batch group max_new temp beta len_pen freeze_ar
ar_every every warmup seed wd clip ar_reader ridge ridge_n from`. Outputs of a stage S in OUT: `S_params.npy` (the AV's
reader, flat), `S_adapter.npy`, `S_ar_head.npy`, `S_ar_params.npy` (only with `ar_reader=1`), `S_config.json`,
`S_log.txt`, `S_samples.txt` (rl: `it activation g fve reward kl tokens...`), `S_eval.txt`.

### The changes to attn_model / hybrid_model

These are optional entry points. With no override they launch exactly the kernels the old code did, so every existing
call gives the same bits. `tests/test_nla_tern.py` runs the base commit's modules and today's on `forward_w` +
`backward` and on `forward` + `step_slots`, and compares the outputs byte for byte.

- `attn_model.tern`: `forward_with(N, tok, rows, emb)` replaces the embedding of token rows[i] with emb[i];
  `forward` is that with no rows.
- `hybrid_model.tern`:
  - `Over { rows, emb }`, `no_over()`, `over(rows, emb)`.
  - `forward_ov(X, P, tok, tgt, w, scale, ov)`: `forward_w` is `forward_ov` with `no_over()`.
  - `hidden(X, P, tok, ov)`: the forward up to the final norm, `X.HF`.
  - `backward_ov(X, P, G, tok, ov)`: the overridden rows add nothing to the embedding's gradient, and `X.DX` holds the
    input rows' gradient.
  - `backward_h(X, P, G, tok, ov)`: from `X.DHB` = dLoss/dHF, without the head.
  - `backward` is now `_head_back` + `_trunk_back` + the same scatter, in the same order.

### Caveats

- **Private codes.** "Train the Model, Not the Reader" (arXiv 2607.20379) shows that when the AV and AR train
  jointly they can agree on a private code: explanations that reconstruct well but don't mean what they say. Here the
  AR's reader is frozen and only a linear head trains, which limits how much the AR can adapt to the AV. `freeze_ar=1`
  goes further and keeps the SFT AR fixed during RL, the control to compare against. The KL to the SFT AV (`beta`)
  keeps the AV's language close to the warm start. The MLX trainer's claim-flip grounding audit is not ported. Use it
  (or read `explain`'s output) before trusting a high FVE.
- These are small models (d ~ 384) explaining themselves, so expect templates more than insight. The FVE against
  the template baseline is the measure that matters.
- Verified here only in the interpreter on tiny random models (Linux; the compiler targets ARM64 macOS + Metal).
  Expect the compiled run to give the interpreter's bits: `test_compiled_equals_interpreter` checks it on a Mac.

## Commands (Mac)

```sh
uv run python -m phase0.nla_prep prep runs/nla-prep --run runs/hybrid-d384-10m-chat-steps --layer 3 \
    --corpus tinystories --windows 256 --positions 8 --k 4 --max-new 48      # DIR/out is made too
uv run python -m tern.compiler examples/nla.tern -o build/nla
export TERN_DEVICE=auto                  # GPU batches (nla.tern has no setenv: no libc extern, so it runs on Linux)
perl -e 'alarm 1200; exec @ARGV' build/nla sft runs/nla-prep runs/nla-prep/out iters=300 batch=8 minutes=15
perl -e 'alarm 2700; exec @ARGV' build/nla rl runs/nla-prep runs/nla-prep/out minutes=40 group=6 batch=8 every=100
#   the control: freeze_ar=1 (into another OUT: mkdir it and copy the sft_* files there first)
perl -e 'alarm 900; exec @ARGV' build/nla eval runs/nla-prep runs/nla-prep/out          # from=sft for the warm start
build/nla explain runs/nla-prep runs/nla-prep/out 0 5 9 n=4
uv run python -m phase0.nla_prep export runs/nla-prep runs/nla-prep/out                # -> <run>/nla/tern/
```

To use it from Python (e.g. the chat inspector, later):

```python
from phase0.nla_prep import load_tern_nla
nla = load_tern_nla("runs/hybrid-d384-10m-chat-steps", layer=3, binary="build/nla")   # None if not exported
texts = nla.verbalize(a, n=4, temperature=1.0)       # a: the residual (D,), real units
a_hat = nla.reconstruct(texts); f = nla.fve(texts, a)
```

There is no hook in chat/server.py yet. `load_tern_nla` + `TernNLA` is the interface it would call.

## Cost (extrapolated, not measured)

grpo.tern at d384 takes ~1.4 s to sample 128 replies of ≤ 80 tokens and ~0.55 s for the update of ~28k tokens (long
bAbI prompts). An RL iteration here, at the defaults, has:

- sampling: 48 samples of ≤ 48 tokens, ~0.5–0.9 s. Decode steps dominate, and there are fewer of them;
- training forwards: 48 × ~60 tokens (~3k), three of them (policy, reference, AR) plus one AR backward of the head,
  ~0.2–0.3 s.

That makes **~1 s per iteration**, or ~2,400 iterations in 40 minutes. `beta=0` drops the two KL forwards.
`ar_reader=1` adds an AR backward through the reader, at about the policy step's cost. SFT runs ~0.1–0.2 s per
iteration (8 sequences), after the ridge init: one AR forward over up to `ridge_n=2048` explanations (~15 s) and a
385 × 385 Cholesky solve on the CPU.

## Tests

`tests/test_nla_tern.py` runs in the interpreter on tiny random hybrids (no MLX, no tokenizer):

- (a) the override with the token embeddings changes no bit, and the old entry points are bit-identical to the base
  commit's;
- (b) the adapter's gradient matches central differences of the numpy forward;
- (c) the AR head's gradient matches numpy, and the AR reader's (`backward_h`) matches central differences;
- (d) tern's FVE matches the Python contract;
- (e) rewards, the k1 KL and the advantages match chat/nla_train.py's functions;
- (f) sft → rl → eval → explain → export → `TernNLA` run end to end, and the SFT loss falls.

`test_compiled_equals_interpreter` is native-only.
