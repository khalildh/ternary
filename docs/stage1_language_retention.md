# Sealed Stage1 language retention

The suite measures language retention before more skill/actor training. Select
windows once, pin their bytes and metadata, and exclude their **whole documents**
from every subsequent training mixture. It is not a new pretraining corpus.

```sh
uv run python -m scripts.stage1_language_retention CORPUS PREVIOUS_VALID TOKENIZER OUT
uv run python -m tern.compiler examples/language_retention_eval.tern
TERN_DEVICE=gpu examples/language_retention_eval retention-eval STEP OUT/windows.npy LOSSES.npy 2
uv run python -m scripts.stage1_language_retention --score OUT/manifest.json LOSSES.npy REPORT.json
```

Selection runs in Tern, on the CPU. The Python harness supplies tokenizer metadata,
runs the selector and independently checks exported spans and hashes. Evaluation
runs the frozen full transformer in Tern, with its grouped head, quantized queries,
integer RoPE/YaRN, attention windows, rotations and code-gate metadata. It allocates
no matrix optimizer state and performs no updates. Each row has its own context:
the first 512 tokens are inputs, the last 512 are next-token targets.

The document digest is SHA-256 of the original uint32 little-endian token bytes,
including the stored terminal EOT (token 0). Unterminated suffixes and empty
documents are unscored. Prior-validation document hashes and duplicate documents
are excluded. Within eligible complete documents, non-overlapping target windows
are ranked by a fixed hash of source ID, document digest and document-relative
offset. Up to eight windows per source are selected. No framing tokens or repeated
samples are inserted to fill short sources.

`manifest.json` records source file hashes, full document hashes and bounds,
input/scored spans, tokenizer identity, fixed source weights, window hashes and
eight fixed qualitative generation prompts. `SEALED.sha256` pins that manifest.
The training ledger must pin this manifest and exclude all listed document hashes,
including unscored parts of those documents. Scoring verifies the seal and window
hash, then averages each source's integer Q16 losses and applies its original
target-share weight. Tiny negative token losses from the integer log approximation
are preserved and reported, rather than clamped.

## Local GPU evidence, 2026-11-08

The sealed `retention_v3` suite contains 62,464 targets across all 16 sources and
117 distinct full documents. Fifteen sources have eight 512-target windows each;
French Wikipedia has only two eligible windows after exclusion. Its original
16/1000 weight remains fixed. Only documents at least 513 tokens long are eligible,
so this suite does not measure retention on short documents. Multiple windows can
come from one long document; this is not 122 independent document observations.

Manifest SHA-256:
`45f70dbfad89eade1d743995bf44790d57b32c7bb729fde453ce79a83ec29476`.

| Checkpoint | Source-weighted language loss |
| --- | ---: |
| Original prepared step 03973 | 3.1587721379 |
| Validation-selected skill step 00224 | 3.2305903528 |
| Expanded 23-component step 00224 | 3.2322054717 |
| Two-update full joint training smoke | 3.2320132713 |

The four actual Metal evaluations took 8.1–10.1 seconds each with at least 49%
system memory free. All 62,464 targets were scored in each evaluation. Raw per-token
losses, per-source breakdowns, commands, binary/source hashes and execution logs
are in `build/stage1/retention_baselines/`; the sealed data is in
`build/stage1/retention_v3/`. Failed earlier selection attempts remain preserved.

The v3 suite corrects a qualitative-prompt framing error: v2 inserted a leading
space before user text that the application's renderer does not insert. Generation
prefixes now come directly from `ternary.tokens.build_prompt`, and a regression
checks their exact tokens against the whole chat template. V2 manifests and first
generation outputs remain preserved. V3's corpus window bytes, source selections,
weights and full-document exclusions are exactly identical to v2, so corpus loss
measurements are reused with this identity proof in
`build/stage1/retention_baselines/v3_report.json`; no metric is recomputed on
different input tokens.

The promotion guard is loss at most start + 0.03 **and** original + 0.08 on this
same sealed suite. For the expanded starting checkpoint this gives a ceiling of
3.2387721379, only about 0.00657 above its starting loss. The two-update smoke
passes this language-only check; it does not establish held-out actor success,
autonomous THINK selection, active-latent language quality or a model promotion.
The eight pinned qualitative prompts were subsequently evaluated through the
shared chat renderer on both original and expanded checkpoints. All 16 replies
had zero skill-forced positions. Original evaluation took 104.3 seconds with at
least 33% memory free; expanded evaluation took 53.7 seconds with at least 38% free.
Outputs and exact token streams are preserved in
`build/stage1/language_generations_{original,expanded}_v3/`.

Both checkpoints give repetitive or incorrect ordinary-language answers. For
example, neither explains Moon phases correctly. The original gives a plausible
factorial example for recursion, while the expanded skill checkpoint emits
`Answer: 1`; this flags an instruction-following concern despite acceptable corpus
loss. These are fixed qualitative diagnostics, not a scored general-capability
benchmark or evidence of useful autonomous coordination. Future promotion must
assess actual answers alongside the retention metric.

Focused checks compare interpreter and native CPU token losses against the
independent grouped-head checkpoint reference, including nondefault query/RoPE
metadata and separate row contexts. Selector checks cover whole-document exclusion,
duplicates, hash ordering, scarce sources and exact spans. Metric checks cover
fixed source weights, seal tampering and signed integer log-rounding output.
