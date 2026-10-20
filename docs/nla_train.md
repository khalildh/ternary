# Trained natural language autoencoders (cross-model)

**Status: provisional** — the trainer has run only with a tiny random-init reader (MLX CPU) on random integer models; no run with a real reader (Qwen2.5-0.5B) on a trained model exists yet, so there are no trained-NLA results. See [research_status.md](research_status.md).

`lens/nla_train.py` (CLI: `python -m lens.nla_train`) trains a *natural language autoencoder* (NLA) for one layer of
our integer models. It uses the MLX model in `nla/mlx_nla.py`. A trained NLA has two halves:
- an **activation verbalizer** (AV) writes a text explanation of a residual-stream activation;
- an **activation reconstructor** (AR) maps the text back to the activation.

The method follows Anthropic's Natural Language Autoencoders (2026,
<https://transformer-circuits.pub/2026/nla/>). There, a model verbalizes its own activations: the AV is trained by
GRPO on the AR's reconstruction score (the fraction of variance explained, FVE), the AR by regression, and both start
from a warm start. Our targets are too small to verbalize themselves (integer ternary transformers and hybrids with
d ~ 64–768). So this is the **cross-model** version, after "Universal Activation Verbalizer" (arXiv 2605.25903) and
"One Adapter Pair per Model" (arXiv 2608.09521): a capable *reader* LLM reads the foreign activation through a
learned injection adapter.

`lens/nla.py` (NLA-lite, a separate module) is the untrained counterpart: a prompted Claude verbalizer and a numpy
reconstructor. Its records in `<model dir>/nla/explanations.jsonl` are this trainer's warm-start data.

## Architecture

```
target model (integer, numpy reference forward: lens/inspector.py trace)
  window of tokens ──► Trace.x[L+1][t] = a  (D,)  real units, the residual after layer L at position t
                          │  z = (a - mean) / std        (stats: lens/nla.py's load_stats, else the train targets)
                          ▼
  ┌──────────────────────── AV = reader + LoRA_av + adapter ─────────────────────────┐
  │ adapter: z ─► Linear(D, kE)  or  Linear(D, h) ─ GELU ─ Linear(h, kE)  ─► k soft   │
  │          tokens (k, E), scaled to the reader's token-embedding RMS              │
  │ prompt:  [chat template + instruction] [k soft tokens at <<ACTIVATION>>] [assistant] │
  │ reader (Qwen2.5-0.5B-Instruct by default) + LoRA_av ─► explanation tokens       │
  └──────────────────────────────────────────────────────────────────────────────────┘
                          │  "The current token is ' cat' after ' the'; it predicts ' sat' ..."
                          ▼
  ┌──────────────────────── AR = the same reader + LoRA_ar + head ───────────────────┐
  │ "Explanation of a language model's internal state: {text}\nThe state:"           │
  │ reader + LoRA_ar ─► final hidden states ─► mean over text + suffix (or last)     │
  │   ─► centered, unit-RMS (fixed at the warm start) ─► Linear(E, D) ─► z_hat       │
│      (the head starts as the ridge probe of z on those features)                 │
  └──────────────────────────────────────────────────────────────────────────────────┘
                          │  a_hat = z_hat * std + mean
                          ▼
  FVE = 1 - |a - a_hat|^2 / |a - mean|^2          (real units; lens/nla.py's definition)
```

Both halves share one copy of the reader's base weights. The LoRA layers are added once, on every linear map of the
last `--lora-layers` blocks. Their weights are swapped in per call: the AV's set, the AR's set, or the frozen SFT AV
(GRPO's KL reference). So one 0.5B reader serves all three roles, with no extra copies of the base weights.

## Training

**Data.**
- Windows come from `--text` (a file) or `--corpus` (a prepared corpus, train split).
- `--positions` positions are sampled per window, never position 0 (BOS).
- The reference forward traces each window; the target is the residual after layer L at each sampled position.
- `--heldout` of the windows are held out, split by window. The records of `explanations.jsonl` are split by a hash
  of their context.
- Warm-start texts come from `explanations.jsonl`: one record per (ids, pos), source `claude` preferred, then the
  highest stored `fve`.
- Every row also gets a *template* explanation. It comes from lens/nla.py's `template_explanation` when that exists;
  otherwise it is the logit-lens template here: the current and previous token, and the logit lens' top 3 next
  tokens at layer L.
- `--sft-source auto` uses the record where there is one, else the template; `claude` uses only Claude records;
  `template` uses only templates.

**Stage 1, SFT (`--sft-steps`).**
- AV: cross-entropy on the explanation's tokens plus the end token, given the soft-token prompt. LoRA_av and the
  adapter are trained.
- AR: first a linear probe, then MSE between z_hat and z with LoRA_ar and the head trained.
  - The pooled features of the warm texts are centered and scaled to unit RMS. This normalization is fixed from then
    on.
  - The head is set to the closed-form ridge regression of z on them; its penalty is chosen on a fifth of the texts
    and logged as `ar_probe`.
  - Why: a reader's pooled states differ little between texts next to their common part (about 1% of the norm for
    the tiny reader). A head trained by gradient descent from a random start barely moves, and the LoRA's first
    steps then shift the common part.
- `--ar-augment` (0.3): that share of the AR's SFT texts is cut to a random prefix of its tokens. Without it, the AR
  reads only finished warm texts and extrapolates wildly on the AV's first, partial or cut-off samples. In the tiny
  smoke run before this option, a held-out round-trip FVE of -3.9 came with an FVE of +0.19 on the full templates.
- Keep `--max-new` above the warm texts' token length. The trainer logs the share that is longer (`sft_data`) and
  warns above 5%: the AV would learn cut explanations.
- Adam, with gradients clipped to norm 1. The learning rate warms up linearly from lr / 100 over `--warmup` steps
  (30, at most a quarter of the stage); GRPO does the same.

**Stage 2, GRPO (`--rl-steps`)**, per step on `--rl-batch` activations:
1. Sample G (`--group`) explanations per activation from the AV (`--temperature`, at most `--max-new` tokens).
2. Reward = FVE of the AR's reconstruction (clipped below at -1) − `--len-penalty` · length / max_new −
   `--beta` · KL. The KL is to the SFT AV: the k3 estimator per token, summed (`--kl k1` for the plain log ratio).
3. Advantages are normalized within each group: (r − mean) / std; a group of equal rewards gets 0.
4. Loss: the clipped surrogate −min(ρA, clip(ρ, 1 ± `--clip`)A), averaged over the real tokens. It trains LoRA_av and
   the adapter for `--ppo-epochs` steps per batch.
5. The AR keeps regressing on the sampled explanations every `--ar-every` steps, at `--ar-lr-mult` × the AV's
   learning rate. This is the paper's joint optimization. `--freeze-ar` keeps the SFT AR fixed instead (see the caveat
   below).

All of these objectives are numpy functions in `lens/nla_train.py`: `grpo_advantages`, `clipped_pg_loss`,
`kl_estimate`, `rewards`, `fve_rows`, `adapter_apply`. The losses take `xp` (numpy or `mlx.core`), so the MLX trainer
differentiates the same code the tests check in numpy.

**Stage 3, evaluation** (after SFT and again at the end; held-out rows):
- `fve_av_ar_greedy` / `fve_av_ar_sampled`: the FVE of the round trip AV → text → AR, over all rows in real units.
- Baselines:
  - `fve_mean`: the train mean, about 0 by definition;
  - `fve_template`: the AR on the template texts;
  - `fve_notes_ar`: the AR on the NLA-lite records; `notes.stored_fve_mean` is their own reconstructor's score.
- `grounding`: the claim-flip audit (below), on the greedy explanations. `grounding_template` runs the same audit on
  the templates as a control.
- `diversity_greedy` / `diversity_sampled` and `per_activation_unique`:
  - the share of distinct texts;
  - distinct-1 and distinct-2;
  - the degenerate rate: fewer than 3 words, one word making up more than half of the text, or mostly one repeated
    trigram.

Everything goes to `<model dir>/nla/trained/log.jsonl`, one JSON line per event: data, config, SFT steps, RL steps
(reward, FVE, best FVE in the group, KL, length, the AR's loss, an example), eval_sft and eval.

### The private-code caveat and the grounding audit

"Train the Model, Not the Reader" (arXiv 2607.20379) shows three things about this setup:
- An NLA can reach a high reconstruction score with *ungrounded* explanations.
- An AV and AR trained together co-adapt a private code: token choices that carry the activation to the AR but mean
  nothing to a human reader.
- Mitigations include keeping the AR fixed or re-fitting it periodically, and auditing the claims.

Two measures here:
- `--freeze-ar`: GRPO optimizes against the SFT AR, which learned to read only the warm-start texts (Claude's and the
  templates). A code the AV invents during RL is worth nothing to it. Compare a run with `--freeze-ar` against one
  without: if the joint run's FVE rises while the frozen run's does not, the gain is a code.
- The **claim-flip audit** (`flip_claim`, `grounding`). Each explanation gets one specific claim negated by rule:
  - its first quoted token is swapped for another explanation's quoted token;
  - else the first antonym is swapped (positive/negative, start/end, singular/plural, ...);
  - else a negation is added or removed.

  The AR reconstructs the flipped text. An explanation is *grounded* when the flip lowers its FVE by at least
  `--ground-thresh` (0.02). The audit reports the grounded share, the mean and median drop, and how often each rule
  fired. A high FVE with a low grounded share is the critique's failure mode. The templates' audit is the reference:
  their quoted tokens are true claims.
- Not implemented: periodic re-fitting of the AR from scratch, and LLM-written flips (only the rules above). See Gaps.

## Using a trained NLA

```python
from lens.nla_train import load_trained
t = load_trained("RUN/step_NNNNN", layer=6)      # None if <model dir>/nla/trained/ has none for layer 6
texts = t.verbalize(a, n=4, temperature=1.0)     # a: (D,) real units -> 4 explanations
a_hat = t.reconstruct(texts)                     # (4, D) real units
t.fve(texts, a)                                  # (4,) per-text FVE
```

The server answers `POST /api/nla/trained_explain {"trace", "pos", "layer", "n", "temperature"}` with
`{"explanations": [{"text", "fve"}], "reader", ...}`, using the trace of an earlier `/api/inspect`. It returns 404
with a hint when the model has no trained NLA for that layer. CLI:

```sh
uv run python -m lens.nla_train explain --model RUN/step_NNNNN --layer 6 --text "Once upon a time" --pos 3 --n 4
```

Files in `<model dir>/nla/trained/` (the model dir is the model path if it is a directory, else its parent):
- `config.json`: the reader, the layer, D, E, k, the adapter, the LoRA settings, the pooling, `emb_rms`, `max_new`
  and the model's file name.
- `weights.safetensors`: `av/lora/*`, `av/adapter/*`, `ar/lora/*`, `ar/head/*`, `ar/norm/*`, and `ref/*` (the SFT
  AV).
- `stats.npz`: the mean and std used for z.
- `log.jsonl`: the training log.
- Tiny readers only: `reader.safetensors` and `reader_tokenizer.json`.

`--out DIR` writes elsewhere. A subdirectory of `trained/`, e.g. `trained/L4/`, holds a second layer, and
`load_trained` finds it by its config's layer.

## A first run on a real checkpoint

On an Apple Silicon Mac, with the repo's environment plus mlx-lm (see Dependencies). The reader downloads from
Hugging Face on first use. Layer = the middle one, which is the default (`layers // 2`).

```sh
uv pip install mlx-lm                    # not yet a project dependency (see below)
M=runs/hybrid_web/step_20000             # an integer hybrid checkpoint, or an integer model .npz
# optional, better warm start: NLA-lite Claude explanations into $M/../nla/explanations.jsonl (lens/nla.py)
uv run python -m lens.nla_train train --model $M --corpus fineweb-edu \
    --windows 256 --len 64 --positions 8 \
    --reader Qwen/Qwen2.5-0.5B-Instruct --k 4 --adapter mlp \
    --sft-steps 600 --sft-lr 2e-4 --batch 16 \
    --rl-steps 300 --rl-batch 8 --group 6 --max-new 64 --rl-lr 2e-5 --beta 0.02 --len-penalty 0.05
# the private-code control: same seed, the AR frozen during RL
uv run python -m lens.nla_train train --model $M --corpus fineweb-edu --windows 256 --len 64 --positions 8 \
    --reader Qwen/Qwen2.5-0.5B-Instruct --rl-steps 300 --freeze-ar --out $M/../nla/trained/freeze_ar
tail -n 1 $M/../nla/trained/log.jsonl | python -m json.tool
uv run python -m chat --model $M          # Inspect -> POST /api/nla/trained_explain on a trace
```

For an `.npz` model, the files go next to it, in `nla/`. For `--text story.txt`, the windows come from that file.
`--resume` continues from saved weights; for example, more RL with `--sft-steps 0 --rl-steps 200`.

Recommended settings:
- reader: 0.5B to iterate, 1.5B for usable explanations;
- k = 4 soft tokens, the MLP adapter;
- LoRA rank 16, scale 2, on every block;
- SFT: 300–1000 steps at 2e-4, until the AR's held-out `fve_template` stops rising;
- GRPO: G = 6–8, β = 0.02 (raise it if the KL climbs past ~5 nats per text), length penalty 0.05, temperature 1.0,
  lr 1e-5 to 3e-5, 200–500 steps;
- always a `--freeze-ar` control, and the grounding audit next to the FVE.

Do not trust an FVE gain that comes with a falling grounded share or a rising degenerate rate.

## Compute on Apple Silicon (estimates)

Below are **estimates, not measurements**: no Mac was available. Assumptions:
- bf16 weights; MLX reaches about 10 TFLOP/s on an M2/M3 Max GPU (about 4 on a Pro, 20 on an Ultra);
- forward ≈ 2N FLOPs per token and forward + backward ≈ 6N, where N is the reader's parameters;
- decode is bandwidth bound, about 400 GB/s on a Max.

Token budgets:
- One SFT step (batch 16): AV ≈ 16 × ~150 tokens (template prompt ~80 + soft 4 + explanation ~60), plus the AR ≈
  16 × ~80 tokens, all forward + backward.
- One GRPO step (B = 8, G = 6, 48 sequences): 64 decode steps, two teacher-forced forwards (the policy's old
  log-probs and the reference's), one forward + backward of the AV on 48 × ~150 tokens, and the AR's forward, plus
  its backward every m steps.

| reader | weights (bf16) | SFT step | GRPO step | 600 SFT + 300 GRPO | memory |
|---|---|---|---|---|---|
| Qwen2.5-0.5B | 1 GB | ~1 s | ~4–6 s | ~0.5 h | 8 GB is enough, 16 GB comfortable |
| Qwen2.5-1.5B | 3 GB | ~3 s | ~12–18 s | ~1.5–2 h | 16–32 GB |
| Qwen2.5-7B | 15 GB (4-bit: 4 GB) | ~15 s | ~60–90 s | ~8–10 h | 64 GB+ (bf16), 32 GB+ (4-bit base, QLoRA-style) |

- The target model's traces cost little next to these: the numpy reference takes seconds for a few hundred windows.
- A Pro chip is about 2.5× slower than the table; an Ultra about 2× faster.
- For 7B, load a 4-bit mlx-community conversion as `--reader`. LoRA trains on the quantized base unchanged.
- For comparison, the open replications spend about $35 for Qwen2.5-7B on one H100 (kameshkanna/nla-train), with no
  cross-model adapter.

## Dependencies

The trainer needs `mlx` (already a dependency) and `mlx-lm`, which is not one yet. The imports sit inside functions,
and the tests skip without them. Proposed change (not committed): an optional group, so Linux CI is unchanged:

```toml
[project.optional-dependencies]
nla = ["mlx-lm>=0.32.0"]
```

Install with `uv sync --extra nla`. On Linux, MLX's CPU build (`uv pip install "mlx[cpu]" mlx-lm`) runs everything,
slowly; the tests use it with a tiny random-init reader.

## Tests

`tests/test_nla_train.py`. The numpy tests always run:
- FVE;
- the advantages' normalization;
- the clipped loss: the sign of its gradient, and no gradient when clipped (finite differences);
- the KL estimators: unbiased by Monte Carlo, k3 ≥ 0;
- the rewards, batching and padding, the adapter's shapes;
- claim flips, diversity and grounding;
- the selection from explanations.jsonl;
- the data from a random integer model's traces.

The MLX tests use a tiny random-init Qwen2 reader with the target's tokenizer (`--reader tiny[:DIM:LAYERS]`):
- SFT lowers both losses;
- GRPO gives finite rewards;
- save and load give the same reconstructions;
- `load_trained(...).verbalize` / `reconstruct` / `fve` have the right shapes;
- the CLI logs every stage;
- the server's endpoint explains a traced position, and returns 404 for an untrained layer.

## Gaps

- Not run on Apple Silicon or with a real reader yet. Hugging Face was unreachable where this was written, so only the
  tiny random-init reader ran (MLX CPU on Linux). A random reader's explanations are meaningless; those runs check
  only the machinery.
- The AR is not re-fitted periodically from scratch. Only `--freeze-ar` is implemented.
- Claim flips are rule-based. An LLM edit (Claude through lens/nla.py) would flip claims that are not quoted tokens.
- GRPO recomputes the policy's log-probs in a separate forward. With `--ppo-epochs 1`, the sampling pass's own
  log-probs could replace it and save one forward per step.
- One layer per trained directory. Reusing an adapter pair across layers (as in 2608.09521) would need a layer
  embedding in the adapter.

## References

- Anthropic, "Natural Language Autoencoders" (2026), <https://transformer-circuits.pub/2026/nla/>.
- Open replications: <https://github.com/kitft/natural_language_autoencoders> (Qwen2.5-7B and Gemma-3 checkpoints);
  <https://github.com/kameshkanna/nla-train> (Qwen2.5-7B, LoRA + TRL GRPO, about $35 on one H100).
- "Train the Model, Not the Reader", arXiv 2607.20379: ungrounded reconstruction, private codes between AV and AR,
  a fixed or re-fitted AR, flipping claims.
- "Universal Activation Verbalizer", arXiv 2605.25903, and "One Adapter Pair per Model", arXiv 2608.09521: a capable
  reader LLM with a learned adapter that injects a foreign model's activation.
- Shao et al. 2024, "DeepSeekMath" (GRPO); Schulman 2020, "Approximating KL divergence" (the k1 / k3 estimators).
