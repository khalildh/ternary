# Model benchmarks

One benchmark suite, written in tern, for every language model in this repo. Each branch builds models a
different way (the integer ternary transformer and its trainer, triadic memories, unlearning, MLX baselines
exported to tern), so the suite fixes the inputs and the code that turns logits into numbers. Only the model
differs between two runs, and the results can be compared exactly.

- `tern/std/modelbench.tern`: the suite. It is a std module, so `import modelbench` works from any program.
- `examples/modelbench_int.tern`: the integer ternary transformer (any `load_imodel` .npz).
- `examples/modelbench_bigram.tern`: a counted bigram model. It is the floor every trained model should beat.
- `examples/modelbench_attn.tern`: the float32 attention models of `triadic/train_memory.py` (the transformer, and
  the hybrid with ternary keys / values and triadic FFNs) on the Apple GPU (`examples/attn_model.tern`, tern gpu
  kernels; exported by `triadic/export_attn.py`). Run it with `TERN_DEVICE=auto` (GPU batches, much faster).
- `examples/modelbench_compare.tern`: tables, and paired differences between runs.
- `tests/test_modelbench.py`: the suite's numbers agree with numpy given the same logits (bigram: 1e-6;
  integer model against `tern/intref.py`: 1e-9; bits per byte, calibration, task accuracies, KL), and compiled
  runs agree with the interpreter.

The metrics follow what current evaluation tools report, so the numbers mean what they mean elsewhere
(sources at the end): lm-evaluation-harness (log-likelihood multiple choice, `acc` / `acc_norm`, bits per
byte, bootstrapped errors), llama.cpp (`perplexity --kl-divergence`: KL to a reference, same top token,
Δp; `llama-bench`: prompt processing / generation throughput), HELM (calibration), RULER /
needle-in-a-haystack (retrieval by context length and depth, effective context length), Zoology
(multi-query associative recall) and the serving benchmarks (time to first token, time per output token,
p50 / p90 / p99).

## Running

```sh
# one JSON line per run is appended to --out; MODELBENCH_COMMIT (or --commit) labels the run
uv run python -m tern.compiler examples/modelbench_int.tern --run -- data/int_train/model.npz \
    --out runs/bench.jsonl --commit $(git rev-parse --short HEAD)
uv run python -m tern.compiler examples/modelbench_bigram.tern --run -- data/train.bin \
    --train-tokens 10000000 --out runs/bench.jsonl
uv run python -m tern examples/modelbench_compare.tern runs/bench.jsonl            # markdown tables

# KL to a reference: run the reference once with any adapter (e.g. the float model a ternary one came from),
# then the others against it; multiple-choice tasks in any of the formats below
uv run python -m tern.compiler examples/modelbench_<ref>.tern --run -- <ref model> --save-logprobs runs/ref.npy
uv run python -m tern.compiler examples/modelbench_int.tern --run -- model.npz --kl-ref runs/ref.npy \
    --tasks data/tasks/hellaswag_val.jsonl,data/tasks/blimp.jsonl --out runs/bench.jsonl
```

Use compiled runs for real models. The interpreter gives the same numbers (tested), but the LM benchmark
takes `exp` of every logit in a loop, which is slow in Python at vocabulary 8192. Cap long runs
(`perl -e 'alarm 3600; exec @ARGV' ./modelbench_int ...`); the machine is shared.

Options (the defaults are the **standard configuration**; compare runs only across the same values):

| option | default | meaning |
|---|---|---|
| `<model>` | | the adapter's model path |
| `--data` | `data/valid.bin` | evaluation tokens: a `.bin` of uint16 tokens (phase0/data.py), cut into consecutive disjoint windows of `len + 1` tokens from the start; or an `.npy` int64 `[N, len + 1]` |
| `--seqs`, `--len` | 64, 256 | number and length of the evaluation windows (16,384 predicted tokens) |
| `--only` | all | a comma-separated subset of `lm,induction,recall,needle,tasks,kl,speed,memory,consistency` (`tasks` and `kl` run only when given files) |
| `--tokenizer` | `data/tokenizer.json` | the BPE of the evaluation tokens, for bits per byte and text tasks; `none` (or a missing file): without |
| `--tasks` | | comma-separated multiple-choice JSONL files (formats below) |
| `--save-logprobs`, `--kl-ref` | | write this model's log-probabilities as a KL reference / compare with one (`--kl-seqs`, default 8 windows) |
| `--seed` | 1 | the synthetic tasks' token streams (`rand_seed`: the same in both implementations) |
| `--tok-lo` | 1 | synthetic tokens are drawn uniformly from `[tok_lo, vocab)` (token 0 is `<|endoftext|>`) |
| `--reps` | 3 | timing repetitions (the median is reported) |
| `--name`, `--commit`, `--out` | | labels and the results file |
| `--induction-seqs`, `--recall-seqs` | 16 | sequences per synthetic task and size |
| `--needle-seqs`, `--needle-threshold` | 8, 0.5 | trials per needle length and depth; the accuracy an effective length must reach |
| `--task-limit` | 0 (all) | items per task file |
| `--speed-prompt`, `--speed-gen` | 512, 128 | prompt and generated tokens of the speed test (llama-bench's pp512 / tg128) |
| any other `--key value` | | passed to the adapter (`B.opt(cfg, "key", default)`) |

## What is measured

All losses are natural-log nats per predicted token, computed in float64 from the model's float32 logits:
`nll = logsumexp(logits) - logits[target]`. Accuracies are exact under random tie-breaking: with `a` logits
above the target's and `e` equal to it (the target's own included), top-k credit is
`clamp((k - a) / e, 0, 1)`. A constant model therefore scores 1/V, not 1.

| group | metrics | what it tells |
|---|---|---|
| `lm` | `nll`, `nll_se` (standard error over sequences), `bits`, `ppl`, `top1`, `top5`, `nll@a-b` (loss at positions [a, b)), `bpb`, `byte_ppl`, `bytes_per_token`, `ece`, `len`, `tokens` | held-out next-token prediction on the same windows for every model. The loss by position shows how much a model gains from a longer context. **Bits per byte** divides the total loss by the bytes of text the targets stand for (from the tokenizer; a special token counts 1 byte), so models with different tokenizers can be compared (lm-evaluation-harness `bits_per_byte`, `byte_perplexity`). **`ece`**, expected calibration error: the top token's probability in 10 bins, Σ (bin share) · \|accuracy − mean confidence\| (HELM's calibration): 0 when a model is right as often as it is confident |
| `induction` | per L ∈ {16, 64, 256}: `nll_first`, `nll_second`, `gain` = first − second, `top1_second` | a random sequence of L tokens, then the same sequence again. A model that copies from context predicts the second copy well. The first token of each copy is not scored |
| `recall` | per K ∈ {4, 16, 64}: `acc`, `nll` | K pairs (key value) with distinct keys, then every key again in random order. Scores the value after each repeated key: in-context associative memory (MQAR-like, made of ordinary tokens, so no model needs training on a special format) |
| `needle` | per L ∈ {64, 256, 1024, 4096}: `acc`, `nll`, `d10.acc` / `d50.acc` / `d90.acc`; `effective_len` | needle in a haystack (RULER's retrieval task) made of tokens: a pair (key value) inserted at 10 / 50 / 90 % depth into L tokens of real evaluation text, the key again at the end; scores the value. The key is drawn among tokens absent from that text. `effective_len` is the longest L whose accuracy reaches `--needle-threshold` with every shorter L passing too (RULER's effective context length). Separates attention (exact lookup at any distance) from fixed-size state |
| `tasks` | per file: `acc`, `acc_norm`, `chance`, `acc_se`, `items`, `skipped`, `hash` (target items: `acc`, `nll`, `ppl`) | multiple choice by log-likelihood, as lm-evaluation-harness: each choice's tokens are scored after the context's; `acc` takes the largest sum, `acc_norm` the largest sum per byte of the choice (the harness divides by characters). An empty context starts from `<\|endoftext\|>`. Context and choice are tokenized separately (the harness tokenizes them together and splits; pieces at the boundary can differ). Lines may be **BLiMP** (`{"sentence_good", "sentence_bad"}`: minimal pairs, no context), **HellaSwag** (`{"ctx", "endings", "label"}`, endings get a leading space) **generic** (`{"context", "choices", "gold"}`, used as given), **partial** (`{"contexts", "continuation", "gold"}`: one continuation scored after each context, WinoGrande's partial scoring in the harness; `acc` only) or **target** (`{"context", "target"}`: LAMBADA; `acc` = every target token is the model's top token, the harness's greedy match, and `nll` / `ppl` of the target); other lines are skipped and counted. `chance` is the mean of 1 / options. An adapter with a batched forward registers `B.set_score_many(f)` (the options of several items as rows of one batch, `--task-batch` options per call, default 8) |
| `kl` | `mean`, `median`, `p99`, `max`, `same_top`, `dp_mean`, `dp_rms`, `tokens`, `hash` | KL(reference ‖ model) per token over the first `--kl-seqs` windows, the share of tokens where both put the same token on top, and Δp = p(target) − p_ref(target), as llama.cpp's `perplexity --kl-divergence` reports for quantized models. Run the reference (a float model) once with `--save-logprobs F` (F.meta records the data it saw), then every other model with `--kl-ref F`. The direct measure of what ternarization or a training method loses against a reference |
| `speed` | `pp_tok_s`, `tg_tok_s`, `ttft_ms`, `tpot_ms`, `tpot_p50_ms` / `p90` / `p99`, `step_ms_first` / `_last`, `prompt`, `gen` | llama-bench's two numbers: prompt processing (`score` on 512 tokens) and generation (128 greedy tokens through the decoder) in tokens / s; the serving metrics: time to first token (the prompt through the decoder), time per output token and its percentiles over every generated token of every rep. `step_ms_first` (early in the prompt) against `step_ms_last` (end of the generation) shows whether a step's cost grows with the context (KV cache) or stays constant (recurrent state). Noisy on a shared machine |
| `memory` | `params`, `weight_mib`, `bits_per_param`, `state_kib@n` for n ∈ {256, 1024, 4096, 16384} | weight storage in the model's own format, and the inference state after n tokens. Both are as the adapter reports them (conventions below) |
| `consistency` | `repeat_identical`, `fingerprint`, `decoder_max_abs_diff`, `decoder_argmax_agree` | whether score is deterministic, and whether the decoder agrees with score on the first 64 tokens. The fingerprint hashes the logits rounded to 1/1024, so runs on two machines or two commits can be checked for the same computation |

A benchmark whose sequence is longer than the model's `max_len` is skipped. The LM windows are cut to
`max_len` and `lm.len` says so. The compare tool does not pair `lm.*` series of different `lm.len`.

## Comparing runs accurately

`examples/modelbench_compare.tern` prints every metric side by side. It then prints, against a base run
(`--base N`, default the first), the **paired difference** of every per-sequence series that both runs
have: `lm.nll`, `induction.L.nll_delta` (second − first copy), `recall.K.nll`, `needle.L.nll`,
`tasks.X.err` (1 − acc per item), `kl.kl`. Lower is better for all of them. That is the mean over
sequences of (run − base), its standard error, z, and a 95 % bootstrap interval (1000 resamples, percentile;
lm-evaluation-harness bootstraps its errors too), which doesn't assume normal differences. Both models
see the same sequences, so the variance between sequences (some text is just harder) cancels. A paired
difference resolves much smaller gaps than two separate means ± their standard errors. |z| ≥ 2 is
reported as better / worse. Task and KL series are paired only when both runs used the same task file /
reference (their `hash` metrics).

Results are comparable only on identical evaluation tokens. Every record carries `data.hash`, a hash of the
exact token windows. The compare tool refuses to pair runs whose hashes differ. In practice that means:

- the same tokenizer (data/tokenizer.json, vocabulary 8192) and the same `data/valid.bin`, which must not
  be part of any training run;
- the same `--seqs`, `--len`, `--seed`, `--tok-lo` (all in the record).

What the suite can't equalize, and what to report alongside a comparison: training tokens and compute,
model size (`memory.*` is there for equal-memory comparisons, docs/equal_memory.md), and noise from
training seeds. A paired z says two *checkpoints* differ on this data. It does not say two *methods*
differ: for that, benchmark several seeds per method.

## Writing an adapter

An adapter is a small program that loads one kind of model and hands the suite a `Model`:

```text
import modelbench as B
from modelbench import Model, Decoder

let cfg = B.config(args())                       # cfg.model: the path given on the command line
# ... load the model from cfg.model ...
fn reset() { ... }                               # forget the context
fn step(token: int) -> tensor[float32, 1] { ... }  # feed one token, return the next token's logits (V)
fn state_bits(n: int) -> int { return ... }      # inference state after n tokens, in bits
let dec = Decoder { reset: reset, step: step }
B.run(Model { name: "my-method d512 L8", vocab: V, max_len: 0, params: P, weight_bits: W,
              state_bits: state_bits, score: B.score_of(dec), decoder: Some(dec) }, cfg)
```

- `score(tokens)` returns the logits `(T, V)` after each token of a fresh context. `B.score_of(dec)` builds
  it from the decoder. A model with a batched forward should pass that instead (it is much faster; the
  integer transformer does) and keep the decoder for `speed` and `consistency`. A model without a
  decoder passes `decoder: None`.
- Logits are float32 natural-log units and need not be normalized. A fixed-point model divides its scale
  out (Q16: `cast(logits, "float32") * (1.0 / 65536.0)`).
- `max_len`: the longest context the model takes (positions of its RoPE table, say), or 0 for no limit.
- Conventions for `memory`: count weights in the format the model is stored in. Trits cost 8/5 bits
  (5 per byte, `.t5`); integers cost their stored width; floats 32 or 16 bits. Constant tables (SiLU,
  RoPE) are not counted. `state_bits(n)` is everything decoding has to keep after n tokens: a KV cache
  grows with n, a recurrent model's memories do not.
- An adapter can read extra options with `B.opt(cfg, "key", "default")`.

### Adapters for the other branches

The triadic models (`examples/triadic_lm.tern`, `triadic_lm_int.tern` on the `triadic-*` branches) already
have the decoder shape: `reset_state()` and `step(token)` returning float32 logits. Their files run a
command-line mode at top level, so the adapter needs the model part in a module first. Move the loading
code and `reset_state` / `step` into `examples/triadic_model.tern` and import it from both
`triadic_lm.tern` and the adapter. Then:

```text
import triadic_model as T
fn reset() { T.reset_state() }
fn step(token: int) -> tensor[float32, 1] { return T.step(token) }
fn state_bits(n: int) -> int { return 32 * T.NL * (T.H * T.DK * T.DK * T.DH + T.D) + 32 * T.D }  # cubes + previous inputs
```

MLX models (float AdamW, BitNet, lf-fused in `phase0` / `phase2`) enter the same way: export the weights,
then write a tern forward pass as the adapter's decoder. Ternary checkpoints already have one
(`phase0.check_forward_int` quantizes them to the `load_imodel` format of `modelbench_int.tern`, and
`examples/forward.tern` runs them with float activations). A float-weight model needs its own. The point
is that the scoring code stays in tern, the same for every model.

## Results: the recommended hybrid (triadic/README.md section 36)

The hybrid (attention with ternary keys and values + triadic FFNs, `train_memory.py --mixer attn --ffn tri
--kv-bits 2`), the matched transformer and the ablations, each trained on 10M TinyStories tokens (seed 0, MLX), in
tern on the GPU (`examples/modelbench_attn.tern`, logits within 3e-5 of MLX, 2e-4 for the dim-384 hybrid), against
the bigram counted on 10M training tokens. Standard configuration (64 × 256 tokens of `data/valid.bin`,
`data.hash` 87059188); records in `triadic/results/modelbench_attn_10m.jsonl`.

```sh
uv run python -m triadic.export_attn export runs/hybrid-d192-10m data/check/attn_lm/hybrid-d192-10m
uv run python -m tern.compiler examples/modelbench_attn.tern
TERN_DEVICE=auto ./examples/modelbench_attn data/check/attn_lm/hybrid-d192-10m/model.npz --name hybrid-d192-10m --out runs/bench.jsonl
```

| model | params | loss | ppl | top-1 | top-5 | bits/byte | induction gain (L 16 / 64) | recall@64 nll | needle acc (64-4096) | prompt tok/s | gen tok/s | KV state @1024 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bigram, 10M tokens | 0.39M | 3.601 | 36.6 | 0.263 | 0.540 | 1.276 | 0.00 / 0.00 | 13.56 | 0 | 20.8k (CPU) | 31k (CPU) | 2 B |
| transformer d192 | 3.34M | **2.091** | **8.09** | **0.516** | **0.787** | **0.741** | 0.48 / 0.25 | 12.45 | 0 | 38.1k | 395 | 6.0 MiB |
| hybrid d192 | 3.45M | 2.279 | 9.77 | 0.490 | 0.761 | 0.808 | 0.04 / 0.12 | 12.71 | 0 | 35.9k | 300 | 0.5 MiB |
| ternary KV only d192 | 3.34M | 2.238 | 9.38 | 0.494 | 0.764 | 0.793 | 0.35 / 0.15 | 12.40 | 0 | 29.0k | 178 | 0.5 MiB |
| triadic FFN only d192 | 3.45M | 2.151 | 8.59 | 0.509 | 0.777 | 0.762 | 0.14 / 0.13 | 12.49 | 0 | 27.8k | 154 | 6.0 MiB |
| transformer d384 | 10.2M | **1.998** | **7.37** | **0.530** | **0.799** | **0.708** | 0.41 / 0.27 | 12.54 | 0 | 19.4k | 206 | 12 MiB |
| hybrid d384 | 10.5M | 2.212 | 9.14 | 0.496 | 0.767 | 0.784 | 0.29 / 0.16 | 12.56 | 0 | 19.1k | 155 | 0.9 MiB |

- Every trained model beats the bigram by far (1.3-1.6 nats/token; a 123-step ternary BitNet checkpoint scored
  4.40, behind the bigram's 3.60: it was undertrained; properly trained models are far ahead).
- Paired against the transformer on the same windows, the hybrid is worse by 0.188 ± 0.007 nats/token (z = 27) at
  dim 192 and by 0.214 at dim 384 (0.121 ± 0.007 against the dim-192 transformer). The ternary cache costs
  0.147 ± 0.007 alone, the triadic FFN 0.060.
- The synthetic in-context tasks are out of reach for 4-layer TinyStories models: no model recalls a random key's
  value (recall and needle accuracy 0 everywhere) and the copy gain on a repeated random sequence is under half a
  nat. The ternary cache cuts the KV state 12× (2 bits per entry + a float32 scale per head vector, against
  float32), which matters for long contexts these models do not use.
- Speed: float32 tern gpu kernels, one GPU batch per forward pass. Prompt processing is batched over the 512
  tokens; generation is one forward pass of ~70 small kernels per token (2.5-6.5 ms, dominated by the GPU round
  trip and launch overheads at these sizes, not by arithmetic). Timings are noisy (a GPU shared with other jobs):
  compare speeds loosely.
- Loss here (2.09-2.28) is below the training script's val (2.11-2.30) because the windows differ (the first 64
  windows of 257 tokens vs 32 batches of 8 × 256).

## Sources

What the metrics follow:

- lm-evaluation-harness: Biderman et al., [Lessons from the Trenches on Reproducible Evaluation of Language
  Models](https://arxiv.org/pdf/2405.14782) (word / byte / token perplexity, bootstrapped standard errors);
  [metrics API](https://lm-evaluation-harness.readthedocs.io/api/metrics/) (`acc_norm`, `bits_per_byte`).
- llama.cpp: [llama-perplexity](https://www.mintlify.com/ggml-org/llama.cpp/api/tools/llama-perplexity)
  (`--kl-divergence-base` / `--kl-divergence`: mean KLD, same top p, Δp);
  [llama-bench](https://www.mintlify.com/ggml-org/llama.cpp/api/tools/llama-bench) (pp / tg tokens / s).
- HELM: Liang et al., [Holistic Evaluation of Language Models](https://huggingface.co/papers/2211.09110)
  (calibration among its seven metrics).
- RULER: Hsieh et al., [What's the Real Context Size of Your Long-Context Language
  Models?](https://astro.paperswithcode.com/paper/ruler-what-s-the-real-context-size-of-your) (needle variants,
  effective context length).
- Zoology: Arora et al., [Measuring and Improving Recall in Efficient Language
  Models](https://arxiv.org/pdf/2312.04927) (multi-query associative recall; fixed-state models need width
  growing with the sequence).
- BLiMP in BabyLM: [Findings of the Second BabyLM Challenge](https://arxiv.org/pdf/2412.05149) (minimal pairs
  scored by log-probability, run on the harness).
- Serving metrics: [BentoML, LLM inference metrics](https://bentoml.com/llm/llm-inference-basics/llm-inference-metrics)
  (TTFT, TPOT, P99); [InferenceBench](https://arxiv.org/pdf/2607.20468) (P50 / P90 / P99 definitions).
