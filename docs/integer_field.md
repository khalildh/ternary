# Bounded memory for the integer hybrid

For the subsequent batched 4M-token trial, see [the streaming experiment](field_stream.md).

Experimental CPU path for one causal sequence, inspired by
[Semantic Gravity Fields, section 3](https://arxiv.org/pdf/2612.17084).
The paper omits its full merge cost, storage gates and recall scoring.
This implementation tests an independent approximation. The ordinary decoder
remains the default. No checkpoint changes or training are required.

## What was tested

- **4,000,000 synthetic rows** through the compiled Tern merge routine. Eight
  seeded, well-separated 8D key clusters with noise, one distinct constant
  value per cluster. Each slot ended with exactly 500,000 members and retained
  its expected large negative value. This checks indexing, 64-bit sums and
  rounding under repeated updates. It exercises neither attention nor language
  understanding.
- **768 real tokens** through compiled Tern on the public next6-l8 step 03973
  browser weights. The source is the beginning of `docs/long_context.md`.
  We compare 190 next-token predictions after the first compaction, using
  positions 577 through 766 to predict 578 through 767 (zero based). Each
  bounded run uses 577 positions with one fixed prefix token. The zero-well
  run gives all remaining space to recent tokens. The full run uses 768 slots
  and never compacts. Lower loss is better.

| Reader | Mean loss (nats) | Top-1 matches |
| --- | ---: | ---: |
| Full | 1.83750 | 107/190 |
| Sliding window | 1.87608 | 102/190 |
| 16 wells | 1.87110 | 104/190 |
| 64 wells | 1.87320 | 103/190 |

The 16-well run matched two additional predictions versus the window.
It also retained 48 more recent tokens than the 64-well run. These small
differences on one passage do not establish which budget generalizes.

- **655 real tokens** in a single passkey probe. A 27-token statement gives
  the same number twice, followed by 600 document tokens and the question.
  We score the leading space and five digits with teacher forcing. Each
  prediction sees the correct earlier tokens. The recall schedule is an oracle
  supplied by the benchmark. It explicitly saves the statement and restores
  it for the query and answer. Every run uses the same token stream.

| Reader | Mean answer loss (nats) | Top-1 matches |
| --- | ---: | ---: |
| Full | 0.03820 | 6/6 |
| Sliding window | 2.26140 | 1/6 |
| 64 wells | 0.05373 | 6/6 |
| 64 wells with explicit recall | 0.05012 | 6/6 |

In this first probe the statement lands in the rows that initialize the
wells. We therefore repeat with 64 additional document tokens before the
statement (719 tokens total). The fact now has to merge into existing wells.
The distance between statement and query stays the same.

| Reader | Mean answer loss (nats) | Top-1 matches |
| --- | ---: | ---: |
| Full | 0.03998 | 6/6 |
| Sliding window | 2.19243 | 1/6 |
| 64 wells | 2.17038 | 1/6 |
| 64 wells with explicit recall | 0.05795 | 6/6 |

The window predicted only the space both times. The field alone predicted
all five digits in the early case and none after the fact moved beyond
initialization. Explicit recall restored all five in both cases. This is
evidence that the decoder can use a supplied record. A useful system still
has to decide what to save and when to fetch it. The probes use the same
number and the same question, so these are placement checks, not independent
accuracy estimates.

[Recorded metrics and input hashes](results/integer_field_next6.json)

These are tiny CPU pilots. They cannot establish long-range accuracy,
independent retrieval, a speedup or a 4M context length. There is no RULER
result. The browser export uses mixed local/global attention with 512-token
local windows. Even this small frame is expensive to refresh on a CPU. The bounded 719-token runs took roughly
220 seconds each with other jobs sharing four Linux x86 CPU cores. Linear
extrapolation at that average rate gives about 14 days for 4M tokens.
Contention and the much larger proportion of post-overflow steps make this
an unreliable runtime forecast.

## How the field works

`examples/hybrid_int_field.tern` wraps a fresh CPU decoder. Call
`Field.new(d, anchor, wells)`, then `Field.step(f, id)` for each token.
Use the returned logits immediately, as the decoder reuses their storage.
The decoder belongs to this stream. Do not mix steps with ordinary prefill,
reset or cache serialization. The evaluator uses integer RoPE and honors
the checkpoint's YaRN, global RoPE, local windows, code gates and query levels.

1. Fill the ordinary frame exactly, saving pre-RoPE K and unquantized V.
   Slots run from the fixed anchor through the wells to the recent window,
   including the current token. Each well starts with one token.
2. When full, fold the oldest recent row into the nearest well by squared
   key distance per layer. Heads share the assignment. A tie takes the first
   slot. Exact int64 K/V sums and counts produce signed nearest-integer means
   with ties away from zero. A well stops at 2^32 members to bound arithmetic.
   With zero wells the departing row drops out.
3. Shift recent rows left. Reapply the checkpoint's rotary tables at the
   bounded positions, then quantize and update the ordinary KV arrays.
   Well positions stay fixed. The query stays at the final position.
   Local masks exclude the wells because the anchor covers sinks and the
   recent budget covers every local window.
4. Add 45426 × min(4, floor(log2(mass))) to each well's Q16 score before
   masking, approximating a capped log-mass correction. The host computes
   floating-point loss only for reporting.
5. Optionally save a recent span as a trusted, checkpoint-specific int32
   activation file with `Field.save_recent`. During `Field.read_step` a
   supplied span temporarily replaces the last wells in the attention read
   with zero bias. Its content leaves the read when the caller stops supplying
   it. The original centroids and sums remain intact. This stores activations
   directly, unlike the paper's text re-encoding. Treat the files as private.
   There is no automatic selection, disk quota or checkpoint authentication.

There is no bridge batch, per-head clustering, age interpolation, topic
protection or Metal kernel. Refreshing the full frame each step after overflow
costs time proportional to frame size. In particular, the uncompressed window
is exact in its saved activations but its re-rotated keys can round differently
from full attention.

## Memory accounting

Persistent cache tensor payload in bytes for frame T, anchor A, wells W,
layers L, width D and heads H (one CPU row):

```
L * (T * (2*D + 8*H + 8*D + 8) + W * (16*D + 8)) + (T-A-1)*2*H*8
```

This counts int8 levels, int32 scales, raw int32 K/V, int64 biases, sums,
masses and the swap index. For next6-l8 (12 layers, D=768, H=8, T=577,
A=1, W=64) this is **63,191,776 bytes**, independent of stream length.
The 27-row recall file adds 1,990,656 bytes of payload on disk and while
loaded. We exclude model weights, rotary tables, runtime overhead, scratch
and evaluation I/O. The evaluation harness keeps input IDs and output scores
for the entire test, so process memory is a separate measure. The 19 MB figure
in the paper was for another architecture and cache implementation.

## Reproduce

From the repository root with the project's Python dependencies and native
compiler prerequisites (see [Linux](linux.md)):

```sh
python -m pytest -n0 -q tests/test_hybrid_field.py
python -m tern.compiler examples/hybrid_int_field_stress.tern -o /tmp/field_stress
TERN_THREADS=1 /tmp/field_stress 4000000
python -m tern.compiler examples/hybrid_int_field_eval.tern -o /tmp/field_eval
TERN_FIELD_EXE=/tmp/field_eval python -m pytest -n0 -q tests/test_hybrid_field.py
```

For an existing integer checkpoint and a one-dimensional int64 token array:

```sh
/tmp/field_eval RUN/step_NNNNN 577 1 64 ids.npy /tmp/example
/tmp/field_eval RUN/step_NNNNN 577 1 64 ids.npy /tmp/key recall 36 27 636 655
```

The second example saves the last 27 rows after 36 input tokens, then reads
the record for positions [636, 655). The output prefix receives `_pred.npy`
and `_loss.npy` indexed by the input token predicting the next one. Ignore
the last loss. The optional `dump` mode writes per-step logits for small tests.

For the public pilot, obtain `model.000.gz` through `model.005.gz` and
`tokenizer.json.gz` from the
[pinned Space export](https://huggingface.co/spaces/loveofdoing/ternary-chat/tree/3164eb538d1455d68a41811c7cced1d787d4d49a/model)
in one local directory. Use a fresh output path outside the checkout.

```sh
TERN_THREADS=1 python -m scripts.research.field_next6 /path/to/model /tmp/field-run /tmp/field_eval
```

The script checks SHA-256, expands the inference weights, verifies both Q14
rotary tables against the export and runs all comparisons. Restored int16
parameters reproduce the exported forward weights and lack training state.
