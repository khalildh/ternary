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

No production recipe or dataset is sealed yet. Small fixtures cover exact short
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
