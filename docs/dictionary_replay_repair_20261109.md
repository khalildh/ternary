# Standalone-success dictionary replay repair

This is a separate Stage 1 run from RAW896, with its optimizer state carried
forward. The earlier joint run, signed teacher captures, checkpoints, and frozen
evaluations remain unchanged. Browser and growth checkpoint audits are outside
this experiment.

## Why this intervention

The earlier joint mix contained 31 `dictionary.compare_known_and_missing` rows
and 62 missing-key-only lookup rows. All 31 successful-result transitions taught
another `<|define|>` after `<|dict_done|>`. Its candidate also emitted a second
`<|define|>` immediately after all 21 successful dictionary results in VALID100.
Those observations motivated this intervention; they were not proof of cause.

The replacement source is the sealed `build/stage1/native_corpus_250k_v1`
TRAIN split. Reconstruction checks all 3,000 TRAIN document spans against their
canonical hashes and supervised-token counts. It verifies the train token/mask
file hashes and the metadata file against the sealed manifest. The 106
standalone-success lookup rows contain 70 distinct canonical definition bodies.
Each selected row has an artifact-verified successful call, exact package
definition tokens, a masked forced reply including `<|dict_done|>`, and a
supervised `According` token next. These are existing offline circuit-verified
records, not newly captured GPU teacher episodes.

The 21 successful VALID100 cases resolve to 15 distinct definition-body hashes
using their exact lookup tokens and the package dictionary. All are excluded,
as are VALID100 document identities. TEST token files are not read.

## Registered comparison

| Property | Prior joint run | Repair |
|---|---:|---:|
| Replaced dictionary records | 31 comparison rows | 33 standalone-success rows |
| Positions in those records | 5,238 | 5,238 |
| Total training visits | 2,177 | 2,179 |
| Unique records | 1,393 | 1,395 |
| Total input positions | 560,860 | 560,860 |
| Supervised targets | 295,361 | 295,419 |
| Optimizer updates | 238 | 238 |
| Learning rate, Q32 | 67,109 | 67,109 |
| Gradient accumulation threshold | 2,048 positions | 2,048 positions |
| Actual context lengths | 26–1,192 | 26–1,192 |

The grouped subset-sum search permits at most one row per canonical body. A
31-row selection cannot reach 5,238 positions under that constraint; 33 can.
Selection is deterministic and uses only identities and lengths, never model
outcomes. The structural schedule search used seed 20261119 and succeeded on
its first attempt. All other record bytes and their relative visit order are
identical. The 64 signed chains and 48 single calls retain eight visits each;
native replay has 1,026 distinct rows and language replay retains 257 documents.

This is **not** an exact per-example matched intervention. Example boundaries,
optimizer grouping, supervised target counts, and per-record backward counters
change. The full old and new groups and slot replacements are saved in
`repair.json`; all 238 group descriptions differ. No records are dropped,
clipped, packed, or padded. Every forward/backward pass uses one independent
whole example at its true length, with context state reset between examples.

Registration:
`6ce4128ea5079ab00326d8cd24770a5540b1a26c5c7de1820ce37abdac93f2f0`.

An initial unregistered preparation caught unsigned `-1` mask wrapping and
stopped before any training. That partial directory is retained as
`model_call_dictionary_repair_v1_prepare_unsigned_mask_failure`. The corrected
preparation passed signed-target checks and the native reader verified all
1,395 rows. A regression test covers this failure.

## Execution and acceptance

Artifact directory: `build/stage1/model_call_dictionary_repair_v1`.
Candidate directory: `runs/stage1-dictionary-repair-v1/step_238`.
Preparation: `scripts/model_call_dictionary_repair_v1.py`.
Training: unchanged `scripts/model_call_chain_mix_v1.py train` with the new
registered directory. It uses the exclusive GPU lease, full D768/L12/V179334
native model on Metal, carried SRM/Etrit state, and the existing resource guard.

The same frozen eight chains, four single calls, VALID100 and two language
suites are required. Fresh chain and single-call development suites remain
diagnostic. Exact answer/call scoring and the archived single-call scorer remain
unchanged, including its known continuation-after-chat-end behavior; first-turn
scoring is reported separately. The acceptance thresholds remain 8/8 frozen
chains, 4/4 frozen single calls, native answers/calls/both at least 58/67/49, and
language CE increases at most 0.03. There is no automatic promotion or second
training run.

Focused validation: six tests passed, including alias-disjoint budget selection,
whole-example optimizer boundaries, signed masks, numeric holdout exclusions,
and first-turn scoring.

Training and evaluation results will be appended after their receipts complete.
