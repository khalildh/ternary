# Verified local-native training source

The frozen source uses the self-contained D768/L12/V179334 canonical package,
local-native-v3 runtime, four-call ledger and unchanged token IDs. It includes
ten local capabilities. Actor/common/provider/latent execution and physical I/O
remain unavailable. This is training data, not evidence of learned invocation.

The final source contains3,000 train documents/273,166 raw tokens,100 validation
documents/9,906 tokens and100 test documents/10,871 tokens. Train supervision is
49,760 native invocation/argument targets plus46,719 grounded answer/END targets;
98,560 forced train tokens are masked. Each supervised target passes the actual
compiled composition deny bit and force/source checks. Across all splits,
143,465,125 exposed graph output/state cells and103,911 target-mask bits match independent definitions.

Python supplies independent protocol expectations, exact normalized int64 math,
HF tokenization and process glue. The compiled Tern writer assembles chat frames,
derives policy versus forced masks, enforces declared family/body/leaf split
ownership and emits the uint32 byte streams. Every output token and mask byte
then matches the independent reference. The native writer accepted3,200 records
and rejected0. It ran inside a452.76-second/800MiB CPU lease, peak768.4MiB,
minimum56% free memory, with no GPU or model inference.

All150 dictionary aliases are included:106 train aliases/70 bodies,21 validation
aliases/15 bodies and23 test aliases/15 bodies. Exact missing-key cases are
separate. Positive filesystem delete has90/2/2 train/validation/test calls under
different composed recipes. Finite VM arguments are reserved before sampling.
JSON arrays use disjoint18/5/4 sequences; both primitive boolean values are
train-only controls. Dictionary holdouts do not establish unseen pretraining
knowledge, and factorial's single test argument9 is a bounded finite test.
The full operation/outcome/count table is in `native_corpus_250k_report.json`.
Counts cover named component/controller/routing/composition/ledger outputs, not
every internal circuit wire or model activation.

The source excludes both sealed language evaluation suites (245 whole documents),
the original validation exclusion union (3,823 documents), exact heldout phrases,
old fuzzer task/family/argument identities and every unsupported MODEL target.
Every composed leaf is checked across splits, including canonical FS byte-history
and Echo's implicit prior result. Literal marker text uses ordinary byte/BPE IDs.
No added THINK occurs anywhere. These origin records do not independently certify
a fixed-window latent-zero-state producer; that adapter has a separate trust gate.

The immutable corpus is `build/stage1/native_corpus_250k_v1`; its manifest seal is
`50fc9d3c58cdfb36a65d34718d90931d3cdc23140e9a8126ea80d21bc79c5fff`.
Its package seal is
`4e70361267162dc6ef0759f7df054c3e1d9c9488705d2d900da592a57e06e3d6`.
Runtime/call manifests retain the previously proved7bd117c1/400716e3 identities.
Earlier stopped memory and operand-bound pilots remain historical artifacts;
the structurally valid700-document pilot is also preserved separately.

Reproduction requires the same sealed package, evaluation manifests, replay
exclusions and legacy fuzzer inputs. Acquire the shared resource lease first:

```sh
PYTHONPATH=. uv run --extra native-data python scripts/stage1_data_guard.py \
  --seconds 600 --mib 800 --report NEW.lease.json -- \
  .venv/bin/python scripts/stage1_native_corpus.py \
  PACKAGE PACKAGE_SEAL CATALOG RETENTION_MANIFEST ASSISTANT_VALIDATION_MANIFEST \
  ASSISTANT_REPLAY LEGACY_FUZZER_ROOT NEW --train 3000 --valid 100 --test 100
```

`scripts/stage1_native_data_report.py` reads the sealed output and emits metadata
for every existing heldout record without choosing a subset. Native prefix
projection is `examples/export_native_task_prefixes.tern`, orchestrated by
`scripts/stage1_native_prefixes.py`. Outputs are `{valid,test}.prefixes.npy`,
`.lengths.npy` and `.record_indices.npy`, preserving every record in original
order. Optional gold metadata uses that same native record-ID order. Validation
prefixes have maximum length120; test prefixes113. SHA generation needs at least
1,024 generated-token capacity and KV capacity covering prefix plus budget.
Model policy evaluation and training are owned by the native GPU runner.
