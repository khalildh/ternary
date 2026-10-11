# Model benchmarks

One benchmark suite, written in tern, for every language model in this repo. Each branch builds models a
different way (the integer ternary transformer and its trainer, triadic memories, unlearning, MLX baselines
exported to tern), so the suite fixes the inputs and the code that turns logits into numbers. Only the model
differs between two runs, and the results can be compared exactly.

- `tern/std/modelbench.tern`: the suite. It is a std module, so `import modelbench` works from any program.
- `examples/modelbench_int.tern`: the integer ternary transformer (any `load_imodel` .npz).
- `examples/modelbench_bigram.tern`: a counted bigram model. It is the floor every trained model should beat.
- `examples/modelbench_compare.tern`: tables, and paired differences between runs.
- `tests/test_modelbench.py`: the suite's numbers agree with numpy given the same logits (bigram: 1e-6;
  integer model against `tern/intref.py`: 1e-9), and compiled runs agree with the interpreter.

## Running

```sh
# one JSON line per run is appended to --out; MODELBENCH_COMMIT (or --commit) labels the run
uv run python -m tern.compiler examples/modelbench_int.tern --run -- data/int_train/model.npz \
    --out runs/bench.jsonl --commit $(git rev-parse --short HEAD)
uv run python -m tern.compiler examples/modelbench_bigram.tern --run -- data/train.bin \
    --train-tokens 10000000 --out runs/bench.jsonl
uv run python -m tern examples/modelbench_compare.tern runs/bench.jsonl            # markdown tables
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
| `--only` | all | a comma-separated subset of `lm,induction,recall,speed,memory,consistency` |
| `--seed` | 1 | the synthetic tasks' token streams (`rand_seed`: the same in both implementations) |
| `--tok-lo` | 1 | synthetic tokens are drawn uniformly from `[tok_lo, vocab)` (token 0 is `<|endoftext|>`) |
| `--reps` | 3 | timing repetitions (the median is reported) |
| `--name`, `--commit`, `--out` | | labels and the results file |
| `--induction-seqs`, `--recall-seqs` | 16 | sequences per synthetic task and size |
| any other `--key value` | | passed to the adapter (`B.opt(cfg, "key", default)`) |

## What is measured

All losses are natural-log nats per predicted token, computed in float64 from the model's float32 logits:
`nll = logsumexp(logits) - logits[target]`. Accuracies are exact under random tie-breaking: with `a` logits
above the target's and `e` equal to it (the target's own included), top-k credit is
`clamp((k - a) / e, 0, 1)`. A constant model therefore scores 1/V, not 1.

| group | metrics | what it tells |
|---|---|---|
| `lm` | `nll`, `nll_se` (standard error over sequences), `bits`, `ppl`, `top1`, `top5`, `nll@a-b` (loss at positions [a, b)), `len`, `tokens` | held-out next-token prediction on the same windows for every model. The loss by position shows how much a model gains from a longer context |
| `induction` | per L ∈ {16, 64, 256}: `nll_first`, `nll_second`, `gain` = first − second, `top1_second` | a random sequence of L tokens, then the same sequence again. A model that copies from context predicts the second copy well. The first token of each copy is not scored |
| `recall` | per K ∈ {4, 16, 64}: `acc`, `nll` | K pairs (key value) with distinct keys, then every key again in random order. Scores the value after each repeated key: in-context associative memory (MQAR-like, made of ordinary tokens, so no model needs training on a special format) |
| `speed` | `score_tok_s`, `decode_tok_s`, `decode_ms_first` / `_last` (ms per token over the first and last 10 % of a `len`-token context), `len` | throughput of the whole-sequence path and of token-by-token decoding. The last 10 % against the first shows whether a step's cost grows with the context (KV cache) or stays constant (recurrent state). Noisy on a shared machine |
| `memory` | `params`, `weight_mib`, `bits_per_param`, `state_kib@n` for n ∈ {256, 1024, 4096, 16384} | weight storage in the model's own format, and the inference state after n tokens. Both are as the adapter reports them (conventions below) |
| `consistency` | `repeat_identical`, `fingerprint`, `decoder_max_abs_diff`, `decoder_argmax_agree` | whether score is deterministic, and whether the decoder agrees with score on the first 64 tokens. The fingerprint hashes the logits rounded to 1/1024, so runs on two machines or two commits can be checked for the same computation |

A benchmark whose sequence is longer than the model's `max_len` is skipped. The LM windows are cut to
`max_len` and `lm.len` says so. The compare tool does not pair `lm.*` series of different `lm.len`.

## Comparing runs accurately

`examples/modelbench_compare.tern` prints every metric side by side. It then prints, against a base run
(`--base N`, default the first), the **paired difference** of every per-sequence series that both runs
have: `lm.nll`, `induction.L.nll_delta` (second − first copy), `recall.K.nll`. That is the mean over
sequences of (run − base), its standard error and z. Both models see the same sequences, so the
variance between sequences (some text is just harder) cancels. A paired difference resolves much smaller
gaps than two separate means ± their standard errors. |z| ≥ 2 is reported as better / worse.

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
