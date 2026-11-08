# General pretraining replay

`examples/build_general_replay.tern` selects and emits complete original EOT0
documents from a bounded prefix of the matching pretraining stream. It preserves
every uint32 token byte and emits an all-one target mask, including EOT. Its
renderer is `uint32-le-eot0-v1/original-pretrain-text`, not chat assembly or an
assistant-role mask. The original stream is a shuffled mixture; source labels
were not retained. Neither exact source proportions nor the presence of all
sixteen sources in this selected prefix is certified.

`scripts/stage1_general_replay.py` runs sequential process stages: metadata and
identity checks, compilation, a native inventory of every complete matching
validation document, exclusion union, native selection, and independent
selection/byte/lineage/mask verification. Python is process and metadata glue
and an independent reference, not the corpus producer. No tokenizer execution,
HF retokenization, model loading, or GPU execution is involved. The verifier
checks the original source hash again before sealing.

The sealed retention and assistant-validation populations contain 245 whole
documents. They and the earlier 3,823-document exclusion inventory are forbidden,
as is every complete document in the matching original validation stream.
Accepted-document duplicates and the sixteen pinned exact generation-prompt
token variants are rejected. The prompt variants are independently decoded with
the checkpoint's pinned byte-piece table and compared with the sealed prompt
strings. This excludes those exact sequences; it does not certify semantic
near-duplicate removal.

The initial source scan is at most four million tokens; the complete-document
output budget is two million. A document that cannot fit the remaining budget
is skipped, never truncated. Source and output spans, raw canonical document
hashes, source identities, code/binary hashes, output masks, tokenizer identity,
and evaluation identities are sealed in `manifest.json`. The output `corpus`
contains train-only auxiliary data; existing sealed evaluations remain separate.
This ordinary local replay is not a trusted mixed-K0 producer receipt.

Run only under the resource coordinator's explicit lease, using a fresh output:

```sh
.venv/bin/python scripts/stage1_data_guard.py --seconds 60 --mib 256 \
  --report /Volumes/PRO-G40/Code/ternary/build/stage1/general_replay_v1.guard.json -- \
  .venv/bin/python scripts/stage1_general_replay.py run \
  /Volumes/PRO-G40/Code/ternary/data/next-small \
  /Volumes/PRO-G40/Code/ternary/build/stage1/local_native_prepared_v2/step_00224 \
  /Volumes/PRO-G40/Code/ternary/build/stage1/retention_v3/manifest.json \
  /Volumes/PRO-G40/Code/ternary/build/stage1/assistant_validation_v1/manifest.json \
  /Volumes/PRO-G40/Code/ternary/build/stage1/assistant_replay_v1 \
  /Volumes/PRO-G40/Code/ternary/build/stage1/general_replay_v1 \
  --scan 4000000 --tokens 2000000
```

The guard retains logs and partial artifacts on failure; a partial output is not
a sealed corpus. Native/interpreter fixtures check canonical hashes, exclusions,
deduplication, phrase removal, whole-document budget behavior, raw large IDs,
unterminated suffixes, all-target masks, fresh-output rejection, and added-token
rejection. Real-source throughput and counts are reported only after the leased
command succeeds.
