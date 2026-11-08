# Complete ordinary source recipe

This extends the source producer from PR328; the frozen PR321 class, implicit-zero
encoding, arrays, exact sidecar schemas and eight-slot pin remain unchanged.
Private producer plans version2 assign complete source-window ranges to bounded
shards. They are not a mixed runner ABI or an admission certificate.

The actual metadata/mask audit found 143 distinct native `N=len(document)-1`
values at most 512, covering 2,940 of 3,000 TRAIN documents. All remaining 60
documents are SHA cases of N937..974. Fixed stride32 would discard 32,715 of 96,479
native policy labels; stride64 would discard 56,821. Merely counting those tails
would not preserve answer learning. The proposed complete recipe instead uses:

- One exact whole-document bucket per short-native N. Every question, call,
  argument, forced result and supervised final answer retains its source context.
- Native long documents use N512 grid starts plus a distinct end-aligned window.
- Assistant replay uses N256/512 grid starts plus distinct end-aligned windows.
  Its 82 documents shorter than 257 tokens have 58 unique exact Ns and get separate
  whole-document language buckets, preserving their 4,752 supervised labels.

No tokens or masks are fabricated. Windows never cross a document or receive
padding. End alignment and the two language N profiles intentionally repeat
source positions; the independent audit reports both unique and duplicated
supervised/masked targets. All-masked windows are checked and omitted. A private
shard with no accepted windows writes coverage evidence without creating an
all-masked training bucket. Exact-N short documents do not lose closing END or
final-answer labels to a remainder.

The metadata upper bound is 237 buckets: 143 exact-native, one long-native,
58 exact-short-language, up to 17 N256 language shards and 18 N512 language shards.
This leaves 19 slots, exceeding the reserved 16 actor slots within the existing
256-bucket limit. Each shard has at most 131,072 input/target cells, keeping each
array near 1MiB. Families, lengths, masks and logical entries are not padded to
invent coverage. The source-only feasibility report is at ignored
`build/stage1/k0_length_audit_v1/report.json`; it did not read token arrays,
authenticate full source bytes or load a model.

`tfs.ordinary_k0_complete.audit_collection` authenticates the original `50fc`/`6f02`
TRAIN inventories and original complete-document membership before and after
verification. It independently reconstructs expected recipe windows from every
whole source document, including target origins/masks and no added THINK anywhere
in that document. Each actual native shard is checked against that source,
including the actual last target. Missing/extra/duplicate windows, omitted TRAIN
documents and dropped policy targets are rejected. Source-window raw hashes are
streamed separately from the collection receipt. The audit checks the accounting
identities `emitted_policy = unique_policy + duplicated_policy` and the analogous
masked-target identity per family.

The production recipe and dataset now have a verified content seal, described
below; independent external producer admission remains separate. Fixtures cover exact short
answers, long end alignment, sharding, duplication accounting, zero padding,
empty-shard rejection and missing-source/window rejection. Full conversion and
source hashing require a separately granted resource lease. The staged command
uses a fresh output and preserves every earlier source/output:

```sh
PYTHONPATH=. /Volumes/PRO-G40/Code/ternary/.venv/bin/python \
  scripts/stage1_data_guard.py --seconds 120 --mib 256 \
  --report /Volumes/PRO-G40/Code/ternary/build/stage1/ordinary_k0_complete_v1.guard.json -- \
  /Volumes/PRO-G40/Code/ternary/.venv/bin/python scripts/stage1_k0_complete.py run \
  /Volumes/PRO-G40/Code/ternary/build/stage1/native_corpus_250k_v1 \
  /Volumes/PRO-G40/Code/ternary/build/stage1/assistant_replay_v1 \
  /Volumes/PRO-G40/Code/ternary/build/stage1/ordinary_k0_selected_assistant_native_v1/profile.json \
  /Volumes/PRO-G40/Code/ternary/build/stage1/ordinary_k0_selected_assistant_native_v1/decoder.json \
  /Volumes/PRO-G40/Code/ternary/build/stage1/ordinary_k0_complete_v1
```

Native Tern derives roles, validates masks, accepts windows and emits training
arrays. Python is process/metadata glue and an independent reference; it does
not assemble training arrays. The dataset capture/profile package remains `4e`.
The learner's immediate checkpoint inventory is separately bound by the later
job and can be a selected trained candidate. The converter loads no model and
emits no actor records, general plaintext, training schedule or promotion claim.
A full audit receipt still needs independent gate authentication; its Boolean
declarations never grant trusted producer admission.

The first production attempt on `1f43274` completed all 237 native shards, then
stopped at the independent source audit. It took 28.719 seconds, peaked at
155,992,064 process-group RSS bytes, retained at least 59% system free memory,
and used no model or GPU. It wrote no seal or successful receipt. The original
`ordinary_k0_complete_v1` output and failed audit are preserved.

The source-audit bug conflated two existing hash domains: native provenance
`plan_sha256` is the canonical semantic JSON digest; the pinned verified-record
TSV separately binds exact raw `plan.json` bytes. The correction requires both
root and verified raw plans to match the TSV and the canonical parsed plan to
match provenance. Regression fixtures use deliberately noncanonical formatting
and reject independently corrupted raw and semantic identities. No upstream
source, provenance or manifest pin is changed.

The staged audit-only recovery below compiles/regenerates nothing. It verifies
the expected original collection/native-binary/source pins, hardlinks immutable
producer artifacts into a fresh directory, authenticates full source inventories
before/after, checks every output against source, and requires exactly 1,744,800
unique policy targets across all 4,552 documents with zero uncovered. It also
requires the entire original producer tree to remain byte-identical. New seals
are written only after those checks. This command passed on verifier `6d46949`:

```sh
PYTHONPATH=. /Volumes/PRO-G40/Code/ternary/.venv/bin/python \
  scripts/stage1_data_guard.py --seconds 90 --mib 256 \
  --report /Volumes/PRO-G40/Code/ternary/build/stage1/ordinary_k0_complete_audit_v2.guard.json -- \
  /Volumes/PRO-G40/Code/ternary/.venv/bin/python scripts/stage1_k0_reaudit.py \
  /Volumes/PRO-G40/Code/ternary/build/stage1/ordinary_k0_complete_v1 \
  /Volumes/PRO-G40/Code/ternary/build/stage1/ordinary_k0_complete_audit_v2 \
  efad8e663108ac65a308f382dfcfabfdb428695e8ef737249191a7052ae92ef9 \
  db0dae6d0923e740943198aa67cd3dd69811dd5d411ff649c3a4fb5a8a66577a \
  175f90dfadad12bc8713e6635cc02c2c104a96583de766afa1d76c7cf9e2cb7c
```

The audit-only recovery passed in 9.587 seconds, peak 144,474,112 process-group
RSS bytes, minimum 62% free memory. It generated no native arrays, compiled no
program and loaded no model/GPU. All original v1 files remained byte-identical.
Fresh paths are immutable hardlinks to the original producer output.

The content seal at `build/stage1/ordinary_k0_complete_audit_v2/CONTENT.sha256` is
`0404973938ff1d58d05c02fb07927d086c560b8fa975b291d9c4ef7c7fdf9e5b`.
The receipt is
`9341c0fa5c45173ecd5169992cc3cdd655da849314a9a4ce2772b75d84ce995d`.
All 237 buckets and 4,552 complete source documents passed. Their 15,677 emitted
windows preserve all 1,744,800 unique supervised source positions, with zero
uncovered labels across all 38 native TRAIN families and assistant replay.
There are 433 omitted all-masked windows. Every last target, source token,
origin/mask and declared overlap was independently checked; raw N+1 witnesses are
in `receipt.windows.jsonl`, SHA
`a22d9d63599b179538cc68b481cdcd464742ab5f3949be5ea0fd57722869db90`.

Intentional profile/end-alignment overlap adds 2,108,669 duplicated supervised
positions: the emitted supervised count is 3,853,469, distinct from 1,744,800
unique source labels. There are 778,628 emitted masked target positions. The
per-family source/covered/duplicated counts and resource report are recorded in
`docs/ordinary_k0_complete_report.json`; the full receipt includes per-N tail,
context-truncation and overlap counts. Source provenance is verified before and
after, with both raw and semantic plan domains authenticated. The files still
declare `trusted_admission=false`: this is no model-quality, mixed-training,
actor-execution or externally trusted producer claim.
