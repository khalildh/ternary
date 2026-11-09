# Stage1 quality corpus

The quality corpus separates three training sources: assistant responses
in natural chat, broad pretraining text, and verified native skill calls
with grounded final answers. It does not change the tokenizer, the model
architecture, the prior frozen corpora, or any heldout suite.

The published starting checkpoint is `next6-l8/step_03973` (October 27),
not the earlier chat-v3 recipe described at the model repository root.
L8 continued a mixed autoregressive and block diffusion objective at
8,192 positions with a 55% long, 10% recall, 35% mixed data sampler.
A skills and assistant continuation is a new adaptation. It should preserve
the inherited context configuration and measure long-context retention.

## Assistant targets

The four sources are original tokenized TRAIN caches, some of whose
eligible documents were not picked by the original mixed-corpus sampler.
The tokenizer's base file is byte-identical to the original next-small
base; the sealed append-only model retains every base ID. The role IDs are
0 EOT, 1 system, 2 user, 3 assistant, and 4 END. The native builder copies
whole original documents and scores assistant content and assistant END
only. It rejects unsupported base control IDs in content. The independent
reference compares every mask and stored source span. No retokenization or
test examples are used.

The first successful sealed tranche, `quality_chat_v2`:

| Source | Documents | Raw tokens | Assistant targets |
| --- | ---: | ---: | ---: |
| SmolTalk2 IF | 2,583 | 2,999,992 | 2,750,782 |
| UltraChat | 2,629 | 2,999,992 | 2,347,471 |
| OASST2 | 6,785 | 2,999,972 | 2,538,574 |
| CodeFeedback | 2,253 | 2,999,901 | 2,479,570 |
| Total | 14,250 | 11,999,857 | 10,116,397 |

Seal: `0b97f6ccfc774e2c3370e7dc95b78dc19f6d7861217d1819ed235063348cab17`.
It excludes the complete original validation inventory across all 37
next-pile2c files, both frozen language suites and the pinned generation
phrases. The deduplicated exclusion set is 35,118 whole documents.
Whole-document hashes and exact token-phrase matching do not establish
semantic deduplication or the factual correctness of chat answers.

The successful native and independent verification took 28.86 seconds
with a process-group peak of 167.7 MiB and a minimum 56% free memory.
The first attempt is retained separately; it stopped on an overly
small validation book length cap and never sealed.

## Broad replay and native calls

The broad builder reads at most 48M tokens of the original mixed TRAIN
stream and verifies each selected EOT-delimited document against its
aligned original `train.docsrc.bin` cell. It uses named source quotas
across web, code, math, and multilingual text, with separate complete
8,193–65,536-token Gutenberg and arXiv quotas. The role/THINK/rollback
controls are ineligible. The native mask is all targets, including EOT,
and there is no chat role reinterpretation. It excludes the sealed
chat tranche and all of that tranche's holdouts. Independent verification
checks the real source label, span, bytes, masks, and global/per-source
counts before sealing.

The native extension uses the existing compiler-backed verifier and Tern
producer. The planned source is 1,088 new TRAIN records: 400 spelling,
320 bounded VM, 128 SHA and 240 compositions. It excludes prior document,
argument, and canonical leaf IDs, 200 exact frozen native holdout prompts,
and legacy family/tuple exclusions. The SHA recipe places all 256 byte
values in real positive messages before continuing with bounded varied
lengths. Sealing requires those values in accepted records; rejected
candidates do not count. VM uses new register/branch templates and
additional bounded tasks; its factorial traces use the same six underlying
TRAIN values with a different program. It excludes prior heldout numeric
values even in the alternate factorial, sum, and Fibonacci encodings.
It does not train a general source parser or enable unsupported tools.

Guarded commands, from the isolated worktree, with a separate resource
lease for each command and fresh output/guard paths:

```sh
repo=/Volumes/PRO-G40/Code/ternary
python_bin=$repo/.venv/bin/python
stage=$repo/build/stage1
export PYTHONPATH="$PWD"
"$python_bin" scripts/stage1_data_guard.py --seconds 180 --mib 400 \
  --report "$stage/quality_chat_v2.guard.json" -- /bin/sh scripts/run_stage1_quality_chat.sh \
  "$python_bin" "$repo/data" "$stage" "$stage/quality_chat_v2"
"$python_bin" scripts/stage1_data_guard.py --seconds 90 --mib 400 \
  --report "$stage/quality_general_v1.guard.json" -- /bin/sh scripts/run_stage1_quality_general.sh \
  "$python_bin" "$repo/data/next-pile2c" "$stage" "$stage/quality_general_v1"
"$python_bin" scripts/stage1_data_guard.py --seconds 900 --mib 800 \
  --report "$stage/quality_skills_v1.guard.json" -- /bin/sh scripts/run_stage1_quality_skills.sh \
  "$python_bin" "$repo" "$stage" "$stage/quality_skills_v1"
```

## Continuation and evaluation

Use the actual optimizer and embedding trit states. The inherited
embedding step scales its quantized eta and gamma by the ratio of the
effective LR to the configured peak. L8's original settings
(`lr=268435 egamma=0.0005 etau=0.05 efrac=5 elr=0`) quantize to Q16
(1311, 33), then give (131, 3) at terminal step LR 26845.
The earlier local retune (`lr=67109 egamma=0.000125 etau=0.05`) gives
(328, 8) when run at its stable peak. Lowering the nominal gamma did
not match the terminal L8 embedding update.

An 8M then 16M cumulative-token continuation is a proposed budget, not a
mix or run commitment. For example, keeping the original peak and
`warmup_tokens=0 decay_tokens=520110080` with the original default Q16
floor, a fixed 16,777,216-token WSD schedule at B1/N8192 gives effective
step LRs 34635, 30744 at the halfway gate, and 26845 at the end. Keep
the configured peak and shape the effective schedule; setting the peak
to the desired starting step rate changes the embedding normalization.
Do not explicitly set `lr_min=0.1` for this reproduction: that spelling
truncates the Q16 floor to 6553 rather than the inherited 6554.

Before promotion, measure the same native free-generation and complete
workflow checks over the frozen local VALID set, both language likelihood
suites and fixed generations, and inherited 8K mix/books and recall
retention at the real context length. No TEST selection. Tool-call
teacher forcing should stay autoregressive. Diffusion honors the existing
target mask, but its clean context can expose later tool output to a
masked invocation. Preserving language diffusion alongside AR skill
training requires an explicit source/objective rule.

The broad tranche has sealed as `quality_general_v1` (seal
`db396c7d27f15f02230c8f2a02d004016b7af6192d7e563728c59a1d9331e453`):
4,051,250 raw and supervised tokens across 4,277 complete documents,
including 951,406 tokens in 40 long Gutenberg and arXiv documents.
The native and independent audit took 6.82 seconds / 110.1 MiB peak.

The continuation producer packages chat, short broad text and each
native source into exact 8,193-token windows, using only complete
original documents. It may repeat a source document to fill an exact
gap; these fillers have explicit lineage and are counted. Each
original document is retained. The long broad source is accessed by
exact within-document starts, including a distinct end-aligned window
when needed. All sources expose native int64 `train.starts.npy`.
No previous model's data RNG is inherited.

After the skill tranche seals, build the start pools and prepare the
immutable continuation plan using the routed trainer binary. These
commands assemble data and replay the proposed draws; they do not
execute the training command in the resulting manifest.

```sh
fresh_pin=$(cat "$stage/quality_skills_v2/SEALED.sha256")
"$python_bin" scripts/stage1_data_guard.py --seconds 120 --mib 400 \
  --report "$stage/quality_windows_v1.guard.json" -- /bin/sh scripts/run_stage1_quality_windows.sh \
  "$python_bin" "$stage" "$stage/quality_skills_v2" "$fresh_pin" "$stage/quality_windows_v1"
windows_pin=$(cat "$stage/quality_windows_v1/SEALED.sha256")
"$python_bin" scripts/stage1_quality_continuation.py "$stage/quality_windows_v1" \
  "$repo/runs/stage1-local-native-20261108-v3/step_00896" \
  docs/verification/stage1_forward_parity_896_20261108/input_auth.json \
  "$repo/data/next-pile2c/valid.bin" "$routed_trainer_binary" \
  "$repo/runs/stage1-quality-raw896-v1" "$stage/quality_continuation_v1" "$windows_pin"
```

The proposed 65/10/15/5/5 shares are chat, broad short, broad long,
old native and fresh native. The first three can run the inherited
language diffusion objective on the global fourth-step cadence;
both native sources are always AR. A new Park–Miller seed of 20261109
produces 1,024 routed steps at 8M and 2,048 cumulative at 16M.
The preparation receipt computes the exact per-source AR scored
targets and diffusion eligible/scored targets and the native
per-family invocation/answer/forced totals for both gates. It pins
the executable and emits separate initial and same-job resume
commands. Before either command runs, the trainer route proof
and the frozen baseline/promotion gates remain necessary.

The fresh native tranche sealed as `quality_skills_v2`, SHA-256
`38c6a25c0ea432115a013fd178c70bd66de124101fec35e7fac38757784d24f0`.
It contains 1,088 distinct TRAIN records / 190,170 raw tokens:
16,083 invocation targets, 16,599 answer targets, and 129,554
forced tokens masked from loss. The spelling tranche covers 325
distinct words and all first letters in each operation; suffix
coverage is 25–26 letters per operation. SHA exercised all 256
positive byte labels in accepted messages of lengths 1–55.
The 320 VM cases include eight bounded templates, and the 240
compositions use four TRAIN-only graphs. Native output bytes and
masks matched the independent reference. Verification took 385.88
seconds, peak 581.2 MiB, minimum 39% system free memory.
The failed v1 Fibonacci bounds attempt remains separate and was
never used for training.
