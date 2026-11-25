# Tryte H-Net experiment

Status: isolated implementation, CPU correctness checks and 512 saved language
adaptation updates. Held-out language quality remains much worse than M5c; graph
adaptation stopped on backward saturation before an unsafe update. See
[measured results](results/tryte_hnet/20261116.md). No replacement is recommended.
The preferred baseline remains the original `runs/tools-unified-m5c/step_05860`.
Later graph-RL snapshots are experimental and must be labelled separately.

## Architecture and sources

A tryte is one symbol with 729 values (six trits), not six autoregressive steps.
Values 0–255 are identical to raw bytes. There is no arithmetic packing of byte
blocks into base729. Only learned chunk boundaries shorten the trunk sequence.

The [2025 public H-Net paper](https://arxiv.org/html/2507.07955v2) specifies a
cosine router over consecutive causal encoder states, hard chunk selection,
EMA dechunking, a confidence straight-through gradient and a ratio loss.
These equations are implemented here. The outer networks are small tanh
recurrences, with trainable width adapters and a residual path, around the
existing frozen integer M5c trunk. This is an adaptation experiment, not a
faithful reproduction of the paper's Mamba outer networks.

The [October 2026 Cartesia post](https://www.cartesia.ai/blog/from-tokens-to-bytes-part-1)
explicitly distinguishes its improved architecture from the public 2025 version
and says releases are planned. Its reported scaling gains cannot be attributed
to this implementation. Its byte-normalized, document-aligned comparisons guide
the evaluation protocol below.

`examples/tryte_hnet.tern` implements the outer forward pass. Output at position
t predicts symbol t+1. A boundary depends on the current and previous encoder
states, never a future input. All selected chunks are retained; there is no
fixed chunk-slot overflow silently merged into the last slot. The first symbol
always starts a chunk. `tryte_hnet_train.tern` differentiates the recurrent
blocks, width adapters, EMA, cosine router, confidence STE and ratio loss.

`tryte_hnet_m5c.tern` injects chunk vectors into `HM.run` without its legacy
embedding or head. It loads only the trunk weights and gains. An unused zero
head supports the existing external-gradient backward API. The trunk is frozen;
the outer parameters are float32. Trunk weights execute as unpacked int8 with
integer row scales. Neither symbol representation nor small vocabulary implies
packed ternary execution. The adapter rejects external-gradient overflow and
observed backward saturation before any update. The retry path discards a
saturated attempt, halves the signed external gradient and restores dX in
float64 before combining it with unscaled direct outer gradients. It keeps the
same iteration/seed and aborts if divisor 256 remains unsafe. CPU tests compare
retry against a direct run at the final scale; this is not bit-equivalence to
unscaled fixed-point rounding.

## Exact skills and control vocabulary

The baseline has vocabulary 179334 and 2204 added special IDs, including 869
padding IDs: 1335 active specials exceed the 473 non-byte tryte values. Circuits
also depend on ordinary legacy IDs (digits, spelling letters, word tables,
question tapes and quoted results). A special-token renumbering alone is wrong.

`tryte_codec.tern` uses typed DATA/CONTROL frames: a tag, three base256 ID digits
in a reserved symbol range, and a terminator. All legacy IDs fit. A legacy event
costs five model symbols; this overhead must be included in training and speed
measurements. Raw language bytes still occupy one symbol each. Skill-visible
data must also be framed when its original token identity matters. Re-tokenizing
raw bytes is not asserted to reproduce the original BPE event stream.

Frame provenance and native source role are supplied by the owning actor;
generated text cannot set them. Partial frames cannot advance native skill
history. `tryte_skill_bridge.tern` forwards complete events to the unchanged
Session2 router, compiled call ledger, arbiter and canonical filesystem. It
preserves the exact token, native role and actor-enable bit. Native forced
results are serialized exactly before another model proposal. New actor
contexts share immutable circuit weights and allocate private histories/parser
state. This is a compatibility transport, not learned routing evidence.

CPU transport checks use the existing real calculator plus a labelled filesystem
plumbing fixture: identical inputs, results, source ownership, arbitration,
call ledger and histories, including opaque replay and budget refusal. They do
not establish actual filesystem semantics or full-vocabulary skill conformance.
Those require the pinned real package's conformance suite.

## Reproduction

Run from this experiment's isolated worktree, using the repository environment:

```sh
TERN_NO_GPU=1 python -m pytest -q -n0 tests/test_tryte_hnet.py
python experiments/tryte_hnet/metadata_reference.py /path/to/tools-unified-m5c/step_05860
TERN_NO_GPU=1 python -m tern.check examples/tryte_hnet_pilot.tern
python -m tern.compiler examples/tryte_hnet_pilot.tern -o build/tryte_hnet_pilot
```

The Python test harness supplies an independent float64 finite-difference check
of every outer parameter family, with a locally frozen confidence-STE reference.
Production forward/backward/transport code is Tern. The metadata reference uses
NumPy mmap to read large array headers without loading the checkpoint; Tern has
no equivalent header-only tensor loader.

The bounded pilot accepts `BASE OUT RAW_TRAIN_TEXT STEPS SYMBOLS WIDTH RATE GPU`.
It requires a fresh output directory and caps itself at 5 updates, 128 symbols
and width 64. It reads the original trunk without modifying it. It is a numerical
and resource smoke test from random outer weights, not an accuracy comparison.
GPU execution requires an explicit reservation on the shared M4 Pro; do not run
it beside training. Use the existing process guard's 25% free-memory floor and
record peak group RSS separately from device allocation (not interchangeable).

On November 16, 2026 the five-step actual D768/L12 M5c trunk pilot passed on the
Apple M4 Pro under an exclusive GPU reservation. Loading took 0.789 seconds;
the first 128-symbol forward/backward/update took 1.158 seconds, including
warmup, and subsequent steps took 0.073–0.088 seconds. Maximum resident set was
1,075,412,992 bytes; OS peak footprint was 1,216,611,816 bytes. Neither is an
isolated peak GPU allocation measurement. Minimum free memory was 60%.
The random outer network selected 53–76 chunks per 128 symbols; this is only a
structural observation. It has not learned useful language compression.
See `experiments/tryte_hnet/structural_pilot_*` for exact commands, telemetry and
logs. Twelve CPU tests passed, including finite-difference gradient verification,
matched source-byte windows and exact transport/ledger equivalence. The driver
test additionally covers forward-only scoring, first-event generation and
signed retry/direct-final-scale gradients for all nine outer parameter families
in interpreter and native execution. Full repository checks remain pending.

## Adaptation and matched evaluation plan

1. Pin baseline checkpoint/config/tokenizer, native package manifests, corpus
   document boundaries, train/held-out split and graph shape/operand keys.
   Retain the baseline's exact verified tool tapes and per-token loss masks.
2. Derive byte language examples from the same source documents as baseline.
   Convert legacy tool events losslessly to typed frames, expanding the original
   supervision mask across model frames and masking every forced-result symbol.
   Byte text and legacy event tapes remain explicitly distinct channels.
3. After a successful structural pilot, allocate an initial adaptation pilot of
   1024 updates at 2048 source symbols/window, width 64, target compression 4,
   frozen 88.8M-parameter trunk, fixed outer learning rate 0.03: 512 language updates then 512 framed graph
   updates. The 2.1M-symbol count is an upper bound, not observed work. The
   language stage actually saw 658348 symbols and took 232.14 block-wall seconds.
   Held-out losses do not select checkpoints or learning rates. Stop on
   saturation or memory pressure. Do not present this short adaptation budget
   as enough to regain the original model's language/tool quality.
4. Use validation to decide whether a longer equal-compute continuation, outer
   network increase, or trunk unfreezing is justified. The original model's
   pretrained checkpoint supplies substantial prior compute; distinguish
   adaptation compute from total historical training. A full from-scratch
   architecture comparison is a different, much larger experiment.
5. Evaluate the original checkpoint, the adapted H-Net, and if affordable a
   byte-alphabet control on identical held-out documents and graph cases.
   Freeze the benchmark before choosing an adaptation checkpoint. Graph metrics:
   argument accuracy, ordered intermediate calls, exact results, stop behavior,
   end-to-end success and actual filesystem cases where the package supports it.
   Teacher-forced transport conformance is reported separately from model-chosen
   invocation and answer accuracy.
6. Language metric: summed NLL divided by `ln(2) * source_byte_count` over exactly
   aligned text. Control loss is separate; control-frame bytes must not inflate
   the language denominator. Include the same document context and boundaries,
   not identical token counts that represent different source text.
7. Measure total encoder/decoder/router/adapters/trunk/circuit parameters and
   file storage, resident CPU and GPU peak, KV/cache and per-actor state. Measure
   prefill and generation latency separately, and end-to-end bytes/sec and
   tasks/sec with equal outputs/budgets. Report observed bytes/chunk, symbols/
   chunk, event-frame overhead, warmup, hardware, training time and compute.
   Do not compare tokenizer tokens/sec with tryte symbols/sec as if equivalent.

Full skill conformance, optimized streaming generation/KV, isolated peak Metal
allocation, byte-alphabet control and end-to-end task-throughput remain
outstanding. Matched held-out likelihood, process memory and the first-event
probe are recorded in the results report. The current batch forward recomputes context;
it must not be advertised as an optimized generation runtime.

## Native data and bounded drivers

`tryte_hnet_data.tern MODE TOKENIZER TOKENS MASK OUT LIMIT` converts at most
1M legacy source tokens. It excludes a leading partial document and the trailing
incomplete document, records offsets, expands masks, and preserves exact BPE
byte pieces. All symbols of the document BOS frame are conditioning, even if
the packed source marks BOS supervised. Language uses `bytes`; skill tapes use
`legacy`, including ordinary IDs on which compiled circuits depend.

`tryte_hnet_adapt.tern BASE DATA OUT INITIAL STEPS MAX_SYMBOLS RATE GPU [OFFSET]`
uses positive STEPS for training and negative STEPS for evaluation; `INITIAL=-`
initializes width64. Prefixes end on legacy-token boundaries. The frozen source
checkpoint is never saved or modified. The evaluation mode also computes outer
gradients for learning-curve instrumentation; use `tryte_hnet_score.tern` for
forward-only latency. `tryte_hnet_baseline.tern` scores the same old-token windows
and supervised raw-byte denominator under the original checkpoint.

The bounded Python runner is process/memory orchestration around native Tern
binaries and the existing qualification guard, not a model implementation. It
requires an already granted exclusive GPU lease, uses fresh output paths,
64-update processes, a 25% free-memory floor, 4GiB group-RSS cap, and a 30-minute
total ceiling. `pin_data.py` hashes the converted artifacts and binaries;
`summarize.py` aggregates saved native measurements.
