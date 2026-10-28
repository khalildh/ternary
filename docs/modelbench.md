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
- `examples/modelbench_hybrid.tern`: the integer hybrid's checkpoints (RUN/step_N); `bench/` builds the task files,
  runs the chat checks and benchmarks a checkpoint in one command (section "The integer hybrid checkpoints").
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
| `--data` | `data/valid.bin` | evaluation tokens: a `.bin` token file (uint16, or uint32 per its directory's `meta.json`: `tern/std/tokfile.tern`), cut into consecutive disjoint windows of `len + 1` tokens from the start; or an `.npy` int64 `[N, len + 1]` |
| `--seqs`, `--len` | 64, 256 | number and length of the evaluation windows (16,384 predicted tokens) |
| `--only` | all but `longctx` | a comma-separated subset of `lm,induction,recall,needle,tasks,kl,speed,memory,consistency,longctx` (`tasks` and `kl` run only when given files; `longctx` only when named) |
| `--tokenizer` | `data/tokenizer.json` | the BPE of the evaluation tokens, for bits per byte and text tasks; `none` (or a missing file): without |
| `--tasks` | | comma-separated multiple-choice JSONL files (formats below) |
| `--save-logprobs`, `--kl-ref` | | write this model's log-probabilities as a KL reference / compare with one (`--kl-seqs`, default 8 windows) |
| `--seed` | 1 | the synthetic tasks' token streams (`rand_seed`: the same in both implementations) |
| `--tok-lo` | 1 | synthetic tokens are drawn uniformly from `[tok_lo, vocab)` (token 0 is `<|endoftext|>`) |
| `--reps` | 3 | timing repetitions (the median is reported) |
| `--name`, `--commit`, `--out` | | labels and the results file |
| `--induction-seqs`, `--recall-seqs` | 16 | sequences per synthetic task and size |
| `--needle-seqs`, `--needle-threshold` | 8, 0.5 | trials per needle length and depth; the accuracy an effective length must reach |
| `--needle-lens` | 64,256,1024,4096 | the needle's lengths L (each run only up to the model's `max_len`) |
| `--task-limit` | 0 (all) | items per task file |
| `--longctx-lens`, `--longctx-seqs`, `--longctx-modes`, `--longctx-data` | 2048,4096,8192; 4; `score`; `--data` | longctx: the context lengths T, windows per length, the adapter's modes, the token file (its directory's `meta.json` dtype: uint16, uint32, trit11) |
| `--longctx-docs` | 0 | 1: every longctx window inside one document of the file (documents end with token 0; a seeded order, each used once while there are more than the windows), so position p is p tokens into one text |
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
| `tasks` | per file: `acc`, `acc_norm`, `chance`, `acc_se`, `items`, `skipped`, `hash` (target items: `acc`, `nll`, `ppl`) | multiple choice by log-likelihood, as lm-evaluation-harness: each choice's tokens are scored after the context's; `acc` takes the largest sum, `acc_norm` the largest sum per byte of the choice (the harness divides by characters). An empty context starts from `<\|endoftext\|>`. Context and choice are tokenized separately (the harness tokenizes them together and splits; pieces at the boundary can differ). Lines may be **BLiMP** (`{"sentence_good", "sentence_bad"}`: minimal pairs, no context), **HellaSwag** (`{"ctx", "endings", "label"}`, endings get a leading space) **generic** (`{"context", "choices", "gold"}`, used as given), **partial** (`{"contexts", "continuation", "gold"}`: one continuation scored after each context, WinoGrande's partial scoring in the harness; `acc` only) or **target** (`{"context", "target"}`: LAMBADA; `acc` = every target token is the model's top token, the harness's greedy match, and `nll` / `ppl` of the target); other lines are skipped and counted. `chance` is the mean of 1 / options. An adapter with a batched forward registers `B.set_score_many(f)` (the options of several items as rows of one batch, `--task-batch` options per call, default 8). An adapter that can give log p(target) without the full distribution registers `B.set_score_targets(f)`: `f(seqs, pos, tgt, greedy)` -> per sequence a (len(pos), 2) float64 tensor of (log p of `tgt[k]` at position `pos[k]` of `score`, the greedy credit `topk(above, equal, 1)` or 0 when `greedy` is false); `tasks`, `induction`, `recall` and `needle` read only that (`lm`, `kl`, `speed`, `consistency` keep the full rows: top-5, calibration, KL, argmax). Without one: `score` / `score_many` and the full rows, as before |
| `kl` | `mean`, `median`, `p99`, `max`, `same_top`, `dp_mean`, `dp_rms`, `tokens`, `hash` | KL(reference ‖ model) per token over the first `--kl-seqs` windows, the share of tokens where both put the same token on top, and Δp = p(target) − p_ref(target), as llama.cpp's `perplexity --kl-divergence` reports for quantized models. Run the reference (a float model) once with `--save-logprobs F` (F.meta records the data it saw), then every other model with `--kl-ref F`. The direct measure of what ternarization or a training method loses against a reference |
| `speed` | `pp_tok_s`, `tg_tok_s`, `ttft_ms`, `tpot_ms`, `tpot_p50_ms` / `p90` / `p99`, `step_ms_first` / `_last`, `prompt`, `gen` | llama-bench's two numbers: prompt processing (`score` on 512 tokens) and generation (128 greedy tokens through the decoder) in tokens / s; the serving metrics: time to first token (the prompt through the decoder), time per output token and its percentiles over every generated token of every rep. `step_ms_first` (early in the prompt) against `step_ms_last` (end of the generation) shows whether a step's cost grows with the context (KV cache) or stays constant (recurrent state). Noisy on a shared machine |
| `memory` | `params`, `weight_mib`, `bits_per_param`, `state_kib@n` for n ∈ {256, 1024, 4096, 16384} | weight storage in the model's own format, and the inference state after n tokens. Both are as the adapter reports them (conventions below) |
| `consistency` | `repeat_identical`, `fingerprint`, `decoder_max_abs_diff`, `decoder_argmax_agree`; with a target scorer `targets_raw_max_abs_diff`, `targets_lp_max_abs_diff`, `targets_greedy_max_abs_diff`, `targets_positions` | whether score is deterministic, and whether the decoder agrees with score on the first 64 tokens; the target scorer (`set_score_targets`) against score's full rows on the first `--consistency-targets-len` tokens (default 64), for the data's next tokens and each row's top token: its log p minus the row's entry (raw), minus the row's log-softmax, and its greedy credit minus the full row's. The fingerprint hashes the logits rounded to 1/1024, so runs on two machines or two commits can be checked for the same computation |
| `longctx` (opt-in) | per mode and T: `nll@a-b` (buckets [0, 256), [256, 512), [512, 1024), [1024, 2048), [2048, 4096), [4096, 6144), [6144, 8192), ... cut at T), `nll`, `nll_se`, `delta` (the last bucket − positions [0, 1024)), `secs_per_window`, `hash`; `offset.i`, `seqs` | the loss by position on `--longctx-seqs` windows of T + 1 tokens of long text (`--longctx-data`; seeded random offsets, the same for every T and mode: the window of T is the first T + 1 tokens of the longest's), at each T of `--longctx-lens`: whether a model keeps using a context longer than it was trained on (`delta` ≤ 0) or its loss climbs past the trained window. An adapter registers `B.set_long_score(f)`, f(tokens, mode, T) → the log-probabilities of tokens[1..] (float64), and names its modes (e.g. RoPE variants) in `--longctx-modes`; without it the modes are `score` (M.score, up to `max_len`). Series `longctx.MODE.T.nll` (per window) pair in the compare tool |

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

## The integer hybrid checkpoints

The integer-only hybrid (attention with ternary / 9-level K and V, triadic FFNs; `examples/hybrid_int_model.tern`,
spec `tern/intref_hybrid.py`) is benchmarked from its training checkpoints (`RUN/step_NNNNN` with `RUN/cfg.npy`,
`RUN/tokenizer.json`). One command per checkpoint:

```sh
uv run --with pyarrow python -m bench.tasks              # once: the task files into data/tasks/ (~40 MB download)
uv run python -m bench.run runs/RUN/step_NNNNN           # standard configuration, appends to runs/bench_hybrid.jsonl
uv run python -m bench.run runs/RUN/step_NNNNN --quick   # while iterating: 200 items per task, 16 LM windows
uv run python -m bench.run runs/RUN/step_NNNNN --sparse THR.npy   # sparse pairs (docs/integer_hybrid.md)
uv run python -m bench.run runs/RUN/step_NNNNN --longctx # + longctx: plain RoPE / YaRN at 2k / 4k / 8k tokens
uv run python -m bench.run --table                       # the table of every run so far
uv run python -m tern examples/modelbench_compare.tern runs/bench_hybrid.jsonl --base 0   # paired differences
```

`bench.run` builds `build/modelbench_hybrid` (`examples/modelbench_hybrid.tern`) when its sources changed, runs the
suite (`lm,induction,recall,needle,tasks,memory,consistency,speed` on every file of `data/tasks/`), then the chat checks
below, and appends one record (the suite's JSON line plus `chat.*` metrics, the `chat.err` series and the replies) to
`runs/bench_hybrid.jsonl`. The metrics print as each part finishes (`# NAME done (S s)` after each part and
`# TASK acc A (N items, S s)` after each task file; they reach a redirected log as they are printed: tern/README.md, Output).
`--device gpu` (default) runs the forward on the GPU in batches of at most 8 sequences
(it shares the GPU with a training run: ~35 min per checkpoint while one trains, and the trainer slows ~20 %);
`--device cpu` gives the same integers on the tensor code, ~3x slower. `--bigram` adds the bigram floor (Witten-Bell
on the first 10M tokens of `data/mix/train.bin`; 500 items per task: its decoder rebuilds a 32768-logit row per token).

The adapter's defaults differ from the suite's: `--data data/mix/valid.bin` (the mixed corpus's held-out tokens) and
`--tokenizer RUN/tokenizer.json` (32768 tokens). `score` is the training forward (`HM.logits`) on the sequence
zero-padded to a power-of-two length (32 up to the window T = 1024), several sequences as the rows of one batch (at
most 8 rows and 512 tokens: one context per length, kept for the run, forward-only through `HM.inference_only`; peak
memory ~4 GB with the GPU); the forward is causal and every other op is per row, so the first n rows are exactly the
n tokens' logits (`tests/test_modelbench_hybrid.py`:
the suite's losses equal `tern/intref_hybrid_decode.py train_logits` to 1e-9, padded batches equal one sequence at a
time, compiled CPU and GPU equal the interpreter). The decoder (`examples/hybrid_int_decode.tern`) is bit for bit the
training forward (`consistency.decoder_max_abs_diff` 0 on the real checkpoints too). `memory` counts the int8 copies
the products read (8 bits per weight, a 32-bit scale per row, 32-bit gains); the checkpoint stores int16 masters for
training. `state_kib@n` is the packed K / V cache (4 bits per 9-level entry, a 32-bit scale per head vector).
A two-level head (cfg NG > 0, V = 243 x 729 for next6) turns each scored row into V float64 log-probabilities
(`two_level`), which dominated the run: so the adapter registers a target scorer (`B.set_score_targets`) that computes
only what `tasks`, `induction`, `recall` and `needle` read. log p(v) = log p(g(v)) + log p(v | g(v)) takes the group
log-softmax (243 scores) and the log-softmax of g(v)'s 729 members, `two_level`'s float64 operations restricted to those
entries, so each log p is the float32 the full row holds, bit for bit (`consistency.targets_raw_max_abs_diff` 0;
against the full row's log-softmax, which the suite read before, the difference is that row's logsumexp, ~1e-7). The
greedy credit (LAMBADA's acc, induction / recall / needle top-1) is exact too: a member of the target's group above it
gives 0; else a token of group h has log p <= log p(h), so only the groups with log p(h) >= log p(target) - 0.001 are
scored, the most probable first, until one holds a token above. `lm` (top-5, calibration), `kl`, `speed` and
`consistency` keep the full rows. `--full-dist 1` turns the target scorer off (the old path, for comparisons);
`--check-targets 1` checks every target row against the full rows (slow). On next6/step_317449 (GPU forward,
`TERN_THREADS=2`, a shared machine): ~7,000 task positions over every task kind give the full rows' log p exactly
(max |difference| 0) and the same greedy credits; 100 items of each task the same item-by-item results; HellaSwag 300
items 163 s -> 15 s, LAMBADA 300 items 243 s -> 6 s, next_recall 20 items 58 s -> 3.6 s, every standard task file
at 100 items 213 s -> 19 s (the forward is most of what is left).
Long windows (a checkpoint trained at T = 8192, e.g. next6-l8): `--attn stored|recompute|auto` (default `auto`:
`recompute` for the windows of T > `--attn-from`, default 2048; `--attn-chunk C`, a multiple of 32 up to 1024, default
0: auto) picks the score forward's attention. `stored` keeps the whole window's scores and probabilities, B·H·T²·10
bytes on the GPU (int64 scores + uint16 probabilities: 5.4 GB at T 8192 on d768 H8) and about 5 B·H·T²·8 bytes of
temporaries on the CPU; `recompute` runs it by chunks of C query rows (`HM.set_infer_attn`: on the GPU the trainer's
`attn=recompute` forward kernels, on the CPU `attend_rows`), B·H·C·T·10 bytes (0.34 GB at T 8192, C 512), with the
same integers (`tests/test_modelbench_hybrid.py` `test_recomputed_attention_*`: stored == chunks of 32 == auto with
windows and YaRN, interpreter and compiled). Contexts of T > 1024 are not cached: only the last one is kept (before,
a 4096 and an 8192 context lived side by side). A T 8192 context still holds ~2.8 GB of per-layer activations (d768
L12, GPU), so an 8192-token task needs ~4.5 GB with the parameters (was ~12 GB, swapping on a 24 GB Mac). On the
CPU the head's rows dominate at long T (~4 GB RSS at T 1024 on next6-l8 either way): use the GPU there.
`--sparse THR.npy` (adapter and `bench.run`; the chat checks too) zeroes the cube's weak pairs by per-pair thresholds
in `score` and the decoder alike (docs/integer_hybrid.md "Sparse pairs"): the run's name gets ` sparse=THR`, and only
the decoder is faster (`speed`'s `tg_tok_s`, `tpot_ms`); `score` stays a dense GEMM on the zeroed pair code.

`longctx` (opt-in: `--only ...,longctx`, or `bench.run --longctx [--longctx-seqs K]`): the adapter's
`B.set_long_score` runs a decoder of T positions per (mode, T) and scores each window with `Dec.score` (log p of the
next token from the integer logits, exact; docs/integer_hybrid.md "Scoring"); modes `plain` (the trained RoPE table,
extrapolated) and `yarn` (YaRN for the target length T), defaults `--longctx-modes plain,yarn` and `--longctx-data
data/mix/valid_gutenberg.bin` (held-out book text). On the GPU ~4.4 / 9 / 20 s per window at T = 2048 / 4096 / 8192:
the default 4 windows × 3 lengths × 2 modes take ~4.5 min (tested: `tests/test_modelbench_hybrid.py` `test_longctx`,
every bucket == the reference decoder). `runs/mix-d768-l12-v3-decay100m/step_268556`, 4 windows:

| T | plain: 0-1024 | plain: last bucket | plain `delta` | YaRN: 0-1024 | YaRN: last bucket | YaRN `delta` |
|---|---|---|---|---|---|---|
| 2048 (last 1024-2048) | 3.61 | 4.549 | +0.936 | 3.64 | 3.624 | −0.019 |
| 4096 (2048-4096) | 3.61 | 5.440 | +1.827 | 3.69 | 3.747 | +0.057 |
| 8192 (6144-8192) | 3.61 | 5.937 | +2.325 | 3.74 | 3.909 | +0.167 |

A YaRN fine-tune (`hybrid_int_train rope=yarn yarn=L`: `rope.npy` = [T0, L] in the checkpoint or its run, the cfg's T
the fine-tune's window) is benchmarked with its own tables, as `hybrid_int_gen` and the trainer's eval read them: every
scored section and the decoder use YaRN for L over T0 (q's table with the attention temperature, k's plain magnitude),
the model's name gets `, YaRN L over T0`, and longctx's `yarn` mode is YaRN for each target T over T0 (`plain`: the
plain table). Without `rope.npy` nothing changes (tested: `test_yarn_checkpoint_*`; the Python scorers that load a
checkpoint, `intref_hybrid_decode.load_params` → `cfg.yarn`, the lens / edit / caption forwards, do the same).
longctx's mode `own` is the checkpoint's own tables at every T (YaRN for L over T0 from `rope.npy`, e.g. next6's
4096 tables at 8192; the plain table without one): what the trainer's `eval seq=T` uses.

**Longer than the trained window: `--max-len N`** (the long-context phase, docs/long_context_phase.md: a 1024-token
checkpoint scored at 4k / 8k). The model's `max_len` becomes N, so `needle` (with `--needle-lens ...,4096,8192`) and
`tasks` score sequences of up to N tokens instead of cutting them to their last T. `--long-path batched` (the
default since 2026-10-27): a sequence longer than T goes through the training forward too, on a window of up to N rows
(power-of-two buckets capped at N, one row per batch past 512 tokens) with the decoder's tables for N positions
(`rope.npy`'s YaRN for L over T0, else the plain table extrapolated; `qlevels.npy`, `window.npy` and the sinks as
everywhere), its attention by chunks past `--attn-from` (`--attn` above): every scored position in one pass, as the
trainer's `eval seq=8192` does. `--long-path decoder` (the old path): a decoder of N positions, the tokens before the
first scored position fed (on the GPU the batched prefill), then one decoder step per position, each scored at its
target only (a 3^11 head's n × V logits at 8k would be 5.8 GB; on the GPU ~3.5 s per 8192-token item on next6). The
two give the same integers: `tests/test_modelbench_hybrid.py` `test_long_sequences_batched_*` (a 64-token checkpoint
with windows and YaRN 64 over 32, lm / needle / tasks at 128-256 tokens: every metric equal, interpreter and compiled
CPU; a two-level head's full rows equal, its target scorer to the logsumexp's ulps as below the window), and
`--tail-from K` (every sequence of more than K tokens through the decoder) gives the batched forward's metrics
(`test_long_sequences_through_the_decoder`). Generation (`consistency`, `speed`) and `longctx` (per-mode tables) keep
the decoder. The adapter's device: set `TERN_DEVICE=gpu` (unset, it runs on the CPU).

**Fixed-length recall** (`examples/next_synth/recall_tasks.tern`, docs/long_context_phase.md §1 item 2):
`data/tasks/next_recall_<kind>_<L>.jsonl`, kinds `passkey` (one pass key), `locks` (2-5 named pass keys, one asked),
`mqar` (16 key : value pairs, the first query) and `bookqa` (a held-out book passage, a sentence near the depth to
continue), L = 1024 / 2048 / 4096 / 8192 tokens of the 3^11 tokenizer (88-100 % of L, context + target as the tasks
bench counts them), 99 items each, 33 at each depth 10 / 50 / 90 % (items in depth order; the `err` series splits by
depth). Target items: `acc` is the exact match of the answer (greedy), `nll` its log-likelihood. Built from held-out
filler (`data/next-pile/tmp/filler.valid.txt`) and books (`data/mix/text/gutenberg.valid.txt`); `NEVER_TRAIN`.

```sh
uv run python -m tern.compiler examples/next_synth/recall_tasks.tern -o build/recall_tasks
./build/recall_tasks data/tasks 7 data/next-pile/tmp/filler.valid.txt data/mix/text/gutenberg.valid.txt \
    data/next/tokenizer.json          # lens=1024,2048,4096,8192 n=99 kinds=passkey,locks,mqar,bookqa
```

### Tasks

Built by `bench/tasks.py` (prompts as lm-evaluation-harness builds them, zero-shot), recorded with sources, licenses,
item counts and sha256 in `data/tasks/MANIFEST.json`. `data/` is git-ignored: the files are rebuilt from the sources.

| task | file | items | split | kind | reported metric | chance | license |
|---|---|---:|---|---|---|---:|---|
| HellaSwag | `hellaswag.jsonl` | 10042 | validation | 4-way, "label: ctx" + ending | `acc_norm` | 25 % | MIT |
| ARC-Easy | `arc_easy.jsonl` | 2376 | test | "Question: q\nAnswer:" + choice (3-5 way) | `acc` | 25 % | CC BY-SA 4.0 |
| ARC-Challenge | `arc_challenge.jsonl` | 1172 | test | same | `acc` | 25 % | CC BY-SA 4.0 |
| PIQA | `piqa.jsonl` | 1838 | validation | "Question: goal\nAnswer:" + solution | `acc` | 50 % | not stated by the authors (research use) |
| WinoGrande | `winogrande.jsonl` | 1267 | dev (xl) | partial: the sentence's end after each filled-in start | `acc` | 50 % | CC BY |
| LAMBADA (OpenAI) | `lambada_openai.jsonl` | 5153 | test | target: the last word (greedy match), its ppl | `acc`, `ppl` | - | MIT (original LAMBADA CC BY 4.0) |
| BLiMP | `blimp.jsonl` | 6700 | 100 random pairs of each of the 67 paradigms (seed 3) | minimal pairs | `acc` | 50 % | CC BY 4.0 |
| capitals | `capitals.jsonl` | 53 | custom | "The capital of X is" + 4 capitals | `acc` | 25 % | this repo |
| facts | `facts.jsonl` | 44 | custom | basic facts, 4 options | `acc` | 25 % | this repo |
| a + b | `arith_add.jsonl` | 100 | custom | "a + b =" (0..20) + 4 near answers | `acc` | 25 % | this repo |
| a * b | `arith_mul.jsonl` | 100 | custom | "a * b =" (1..12) + 4 near answers | `acc` | 25 % | this repo |
| facts_big | `facts_big.jsonl` | 881 | custom | world knowledge in 15 categories (`category` field), 4 options | `acc` | 25 % | this repo |

Training splits, for later task fine-tuning only, in `data/tasks/train/` (same formats): HellaSwag 39807, ARC-Easy
2233, ARC-Challenge 1107, PIQA 15847, WinoGrande (xl) 40398 items, after removing every training item that shares a
13-word sequence (the GPT-3 / harness decontamination rule) or its whole normalized context with any evaluation item
(98, 18, 12, 266 and 0 items dropped).

### Contamination rules

1. Never train on a file of `data/tasks/*.jsonl` (the evaluation files), nor on the chat-check questions. Fine-tune
   only on `data/tasks/train/`, which is decontaminated against all evaluation files; rebuild it with `bench.tasks`
   after adding an evaluation task.
2. Keep `lambada_openai`, `blimp`, `capitals`, `facts`, `facts_big`, `arith_add`, `arith_mul` and the
   `next_recall_*` files (`NEVER_TRAIN` in `bench/tasks.py`) out of every fine-tuning run, training splits included: they are the check that a gain on the
   trained tasks generalizes rather than fits their format. Report them next to the trained tasks.
3. Compare only records with the same task file hashes (`tasks.X.hash`; the compare tool refuses to pair others) and
   the same `data.hash`. A task fine-tune changes what a task measures: report the base checkpoint beside it.
4. Known overlap not removed: the pretraining corpus (FineWeb-Edu, Wikipedia, Gutenberg, ...) was not decontaminated
   against these benchmarks (LAMBADA's passages come from novels; ARC questions are school science). The chat-check
   questions were checked verbatim against every training text of `data/mix/text/` (none occurs).

### Chat checks

`bench/chat_checks.py`: 50 fixed questions (10 capitals, 10 arithmetic, 10 yes / no facts, 8 "repeat this", 12 short
instructions) in the chat template (`ternary/tokens.py render_template`, no system prompt), greedy (temp 0) through the
compiled decoder (`chat/engine.py HybridBackend`), 96 new tokens at most, stopping on `<|end|>`. Metrics: `chat.acc`
(answer string match on the reply up to its first chat marker: a whole-word phrase among the first 12 words; the
first number not in the question; the first yes / no), `chat.acc.<kind>`, `chat.stop_rate` (replies that end on
`<|end|>`), `chat.rep4` (share of repeated 4-grams of reply tokens), `chat.mean_len` (tokens); the set's hash
`chat.hash` (fixed in `tests/test_bench.py`). The replies are kept in the record (`chat_replies`).

    uv run python -m bench.chat_checks runs/RUN/step_NNNNN [--device cpu|gpu]

### Image checks (stub)

`bench/vision.py` defines the formats (`{"image", "caption"}`: caption NLL after the image; `{"image", "question",
"choices", "gold"}`: VQA multiple choice) and their scorers over a `loglik(image, context, continuation)` function.
Not wired: the hybrid on main has no image projector. Follow-up: a mode of the adapter that prefixes the projector's
image tokens (the vlm branch), held-out COCO 2017 val captions and a multiple-choice VQA sample, and `--vision` in
`bench.run`.

### Baselines

Standard configuration (64 × 256 tokens of `data/mix/valid.bin`, `data.hash` 1635034668; every task file whole;
chat checks at 96 tokens), GPU, commit 0a03d24; records in `runs/bench_hybrid.jsonl` (git-ignored; rebuild with
the command above). Accuracies in %, HellaSwag `acc_norm`, the others `acc`; LAMBADA `acc` is the greedy last-word
match. The bigram's tasks are its first 500 items (standard errors ~2 %). The d768 L12 hybrid has 114M parameters
(109 MiB as int8).

| model | tokens | loss | bpb | HellaSwag | ARC-E | ARC-C | PIQA | WinoGr | LAMBADA (ppl) | BLiMP | capitals | facts | a+b | a*b | chat | stop | rep4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bigram (10M tokens) | 10M | 5.775 | 2.091 | 26.2 | 25.6 | 18.6 | 53.6 | 47.5 | 0.0 (1.6M) | 48.1 | 26.4 | 29.5 | 17.0 | 31.0 | - | - | - |
| mix-d768-l12-d15/step_40285 (base, decayed) | 165M | 3.268 | 1.183 | 27.3 | 37.1 | 17.4 | 57.0 | 51.8 | 14.0 (705) | 69.7 | 41.5 | 54.5 | 19.0 | 32.0 | 12 | 0 | 68 |
| sft-mix-d768/step_04883 (chat SFT of the base) | +20M | 3.370 | 1.220 | 26.9 | 37.4 | **18.8** | 56.9 | 51.8 | 13.4 (1064) | 69.4 | 45.3 | 52.3 | 17.0 | 39.0 | 8 | 6 | 50 |
| mix-d768-l12-v2/step_65916 (constant lr) | 270M | 3.334 | 1.207 | 26.6 | 34.5 | 18.5 | 56.5 | **52.3** | 14.3 (640) | 70.1 | 43.4 | **59.1** | **25.0** | 39.0 | 10 | 4 | 59 |
| mix-d768-l12-v3-decay15m/step_247804 (1B stable + 15M decay) | 1.015B | 3.003 | 1.087 | 27.5 | 41.0 | 17.7 | 57.5 | 50.6 | 21.2 (224) | 73.1 | 81.1 | 56.8 | 19.0 | 47.0 | **30** | 14 | 42 |
| mix-d768-l12-v3-decay100m/step_268556 (1B stable + 100M decay) | 1.1B | **2.913** | **1.055** | 27.8 | **43.0** | 18.4 | **58.1** | 51.7 | **22.6 (190)** | **74.5** | **83.0** | **72.7** | 18.0 | 51.0 | 20 | **28** | 33 |
| sft-v3-chat/step_19532 (chat SFT of the 100M decay) | +80M | 3.143 | 1.138 | **28.0** | 39.3 | 18.2 | 58.0 | 51.1 | 18.4 (427) | 73.0 | 62.3 | 70.5 | 18.0 | **57.0** | 16 | 26 | 16 |
| vlm3-s2/step_09034 (VLM stage 2 of the chat SFT, 10 % text) | +63M | 3.771 | 1.366 | **28.0** | 36.2 | **20.0** | 57.2 | 49.7 | 12.5 (2887) | 69.1 | 45.3 | 54.5 | 21.0 | 46.0 | 26 | **68** | 12 |
| vlm3-s2mix/step_13917 (VLM stage 2, 35 % text replay) | +83M | 3.174 | 1.149 | 27.7 | 39.6 | 18.9 | 56.9 | 49.7 | 16.7 (550) | 72.0 | 52.8 | 63.6 | 16.0 | 49.0 | 26 | 64 | **11** |
| standard error (base) | | 0.124 | | 0.4 | 1.0 | 1.1 | 1.2 | 1.4 | 0.5 | 0.6 | 6.8 | 7.6 | 3.9 | 4.7 | 4.6 | | |
| chance | | | | 25 | 25 | 25 | 50 | 50 | 0 | 50 | 25 | 25 | 25 | 25 | | | |
| GPT-3 Small 125M, zero-shot (Brown et al. 2020, Table H.1) | 300B | | | 33.7 | 43.6 | 26.6 | 64.6 | 52.0 | 42.7 (18.6) | | | | | | | | |
| GPT-2 small 124M, lm-evaluation-harness (secondary) | ~10B | | | 31.1 | 43.8 | 22.4 n | 62.8 n | 51.6 | 32.6 (40) | | | | | | | | |
| GPT-2 small 117M (Radford et al. 2019, Table 3) | | | | | | | | | 46.0 (35.1) | | | | | | | | |

(n: `acc_norm`. The GPT-2 harness numbers vary by about a point between reports; GPT-2's own LAMBADA number was
measured on its own preprocessing, the harness's `lambada_openai` is lower. GPT-3 Small used normalized scoring for
some tasks, `Answer:` prompts as here.)

Paired against the base (`modelbench_compare.tern --base 0`, |z| ≥ 2 = a real difference): the SFT model's held-out
loss is worse by 0.103 ± 0.010 nats (z = 10.8: chat fine-tuning shifts it away from web text) and the constant-lr v2
checkpoint by 0.066 ± 0.008 (z = 8.0: 64 % more tokens but no lr decay; the decay matters more than the tokens). On the
tasks no difference reaches |z| = 2 except v2's ARC-Easy (2.6 points worse, z = 2.8); chat accuracy 12 / 8 / 10 %
(± 4.6) is not distinguishable either. What the numbers say about these checkpoints:

- They are far above the bigram on everything that needs more than word statistics (loss 3.27 vs 5.78, BLiMP 70 vs
  48 %, LAMBADA 14 vs 0 %, induction gain 10 nats on random tokens, recall@16 38 %), but at or near chance on the
  commonsense benchmarks (HellaSwag 27, WinoGrande 52) and below GPT-2 small everywhere (165-270M training tokens against
  ~10B for GPT-2 and 300B for GPT-3 Small).
- ARC-Easy 37 % and PIQA 57 % are clearly above chance (z ≈ 12 and 6): some world knowledge. Capitals (42-45 %)
  and facts (52-59 %) as continuations are above chance; small-number arithmetic is at chance.
- Chat: the base and the SFT model both fail almost every chat question (12 / 8 %, mostly "repeat" items); the SFT model
  ends 3 of 50 replies on `<|end|>` within 96 tokens (the base 0) and repeats itself less (rep4 0.50 vs 0.68), but its
  answers are long generic text ("The capital of Portugal is a complex and multifaceted concept ..."). The chat checks
  are where task / instruction fine-tuning has the most room.
- The decoder is bit for bit the forward on all three (`consistency.decoder_max_abs_diff` 0); 4.1k tokens / s prompt
  processing and 57 tokens / s generation on a GPU shared with training.

The 1B-token run (v3: v2's stable phase continued to 1B tokens at constant lr, then a 15M-token linear decay; its
held-out loss on the trainer's split went 3.283 -> 3.089 over the decay, after 3.288 / 3.289 / 3.283 at 0.8 / 0.9 /
1B), paired against the base: held-out loss -0.264 ± 0.010 nats (z = -26), LAMBADA -7.3 points (z = -14, ppl 705 ->
224), BLiMP -3.4 (z = -6.6), ARC-Easy -3.9 (z = -4.2), capitals 41 -> 81 % (z = -5.8, 53 items), a*b 32 -> 47 %
(z = -2.5), chat 12 -> 30 % (z = -2.9; 14 % of replies stop on `<|end|>`, rep4 0.42); induction at 64 / 256 tokens
better (z = -5.9 / -15.7). HellaSwag, ARC-Challenge, PIQA, WinoGrande, facts and a+b do not change (|z| < 1): the
commonsense multiple choice stays near chance at 6x the tokens, while language modelling, long-context use and
recall of frequent facts improve.

A 100M-token decay from the same stable checkpoint (trainer split 3.279 -> 2.978) improves on the 15M one again:
held-out loss 3.003 -> 2.913, LAMBADA 21.2 -> 22.6 (ppl 224 -> 190), BLiMP 73.1 -> 74.5, ARC-Easy 41.0 -> 43.0, facts
56.8 -> 72.7 %, a*b 47 -> 51 %, recall@16 36 -> 45 %, induction@256 top-1 0.86 -> 0.89; more replies stop on
`<|end|>` (14 -> 28 %, rep4 0.42 -> 0.33) and chat accuracy is 20 % (30 before, ± 4.6). Generation 500 tokens / s,
prompt processing 13.9k tokens / s.

A chat SFT of that checkpoint (`sft-v3-chat`: 80M tokens of `data/sft-mix`, 73M SmolTalk dialogue + 8M pretraining
text, loss on the replies only, peak lr 2^-14 with a 20 % decay; its own validation 1.746) trades web-text modelling
for dialogue form: held-out loss 2.913 -> 3.143, LAMBADA 22.6 -> 18.4, capitals 83 -> 62 %, ARC-Easy 43.0 -> 39.3,
facts and the multiple choice about level (70.5 %, HellaSwag 28.0), a*b 51 -> 57 %. Replies repeat less (rep4
0.33 -> 0.16) but stop no more often (26 %) and chat accuracy stays within the noise (16 %). Sampled replies follow
the format (a greeting, a code block with `s[::-1]`) and drift off-topic within a sentence or two; greedy completions
still loop.

The VLM (docs/vlm.md) built on that chat model: stage 1 trains the projector only (26M tokens of COCO captions, its
validation 2.756), stage 2 the projector and the model on LLaVA-Instruct conversations. With 10 % text-only chat in
stage 2 (`vlm3-s2`, 37M tokens, validation 1.798) the text skills fall: held-out loss 3.143 -> 3.771, LAMBADA 18.4 ->
12.5, capitals 62 -> 45 %, facts 70.5 -> 54.5 %, while replies stop on `<|end|>` far more often (26 -> 68 %). Stage 2
again from stage 1 with 35 % text replay (`vlm3-s2mix`: the same 37M image tokens + 10M tokens of the chat SFT's
documents + 10M fresh pretraining tokens, `data/vlm/stage2-mix`) reaches the same image validation (1.802) and keeps
most of the text: loss 3.174 (chat model 3.143), LAMBADA 16.7, BLiMP 72.0, facts 63.6 %, capitals 52.8 %, stop 64 %,
rep4 0.11. Its captions of held-out val2017 images name the main objects and scene (a bear on a green field, a skier
on a snow-covered slope, a red double-decker bus on a city street) and still invent or repeat details.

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
- Reference scores: Brown et al., [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (GPT-3,
  Table H.1: zero-shot scores of every model size; GPT-3 Small = 125M parameters, 300B tokens; 13-gram
  decontamination); Radford et al., [Language Models are Unsupervised Multitask
  Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
  (GPT-2, Table 3: LAMBADA 45.99 % / ppl 35.13 at 117M); GPT-2 124M under lm-evaluation-harness as reported in
  [bardiaegz/gpt2-124m-fineweb](https://huggingface.co/bardiaegz/gpt2-124m-fineweb) (a model card, secondary: HellaSwag
  acc_norm 29.6-31.1, ARC-E 43.8, ARC-C acc_norm 22.4, PIQA acc_norm 62.8, WinoGrande 51.6, LAMBADA 32.6).
- Tasks: HellaSwag (Zellers et al. 2019), ARC (Clark et al. 2018), PIQA (Bisk et al. 2020), WinoGrande (Sakaguchi et
  al. 2019), LAMBADA (Paperno et al. 2016; OpenAI's version via EleutherAI/lambada_openai), BLiMP (Warstadt et al. 2020);
  prompts as lm-evaluation-harness's task definitions (hellaswag preprocessing, `Question: ...\nAnswer:`, WinoGrande
  partial scoring, LAMBADA last word).
