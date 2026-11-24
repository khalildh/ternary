# Standalone-success dictionary replay repair

The completed repair passes the native and language gates, but fails the chain
gate and remains **unpromoted**. Successful dictionary cases improve from 0/21
to 14/21 exact answers and recover 21/21 exact calls. Frozen chains regress from
2/8 to 0/8; development chains regress from 3/8 to 1/8.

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

## Completed training and native/language results

Training completed all 238 updates and 2,179 visits in 885.13 seconds on Metal.
All 75 SRM counters and the Etrit counter advanced by exactly 238. The guard
confirmed GPU execution, no CPU fallback, and no remaining child processes.
Peak process-group RSS was 5,351,696 KiB; minimum free memory was 41%.
Chain TRAIN loss decreased from 1.02639 to 0.09521 across eight presentations;
this is a training-fit measurement, not a held-out success rate.

Checkpoint SHA-256:
`cf3634d1cdc5f1d334cf896a61d587dc2e9d377e0d92c671fb52d7abbc136bd2`.
Descriptor:
`f5b80f5802ed71248cb23ee509f6772c4a634e944abb9cd93de0e69349247ec1`.

| Frozen VALID100 metric | RAW896 | Prior joint | Repair |
|---|---:|---:|---:|
| Exact answers | 58 | 51 | 65 |
| Exact ordered calls | 67 | 46 | 67 |
| Both | 49 | 45 | 59 |
| Stopped | 90 | 82 | 98 |

All 100 native evaluation processes completed cleanly in a combined 594.20
seconds. All three native acceptance thresholds passed. No answer normalization
or scoring changes were applied.

| Language metric | RAW896 | Repair | Increase | Allowed increase |
|---|---:|---:|---:|---:|
| Retention CE | 3.204514 | 3.218968 | 0.014454 | 0.03 |
| Assistant CE | 1.994009 | 2.007264 | 0.013255 | 0.03 |

Both language gates passed. This does not mean language loss improved: it means
the measured increases stayed within the original acceptance limits.

The 21 successful dictionary cases now produce 14 exact answers and 21 exact
call sequences, compared with 0/0 for the prior joint candidate and 5/21 for
RAW896. All 21 transition immediately to `According` after `<|dict_done|>`;
the prior candidate transitioned to `<|define|>` in all 21. The first calls and
forced results are identical across all three checkpoints for all 23 dictionary
cases, including the two missing-key queries. Missing-key next tokens remain
unchanged. The other 79 cases retain the prior joint candidate's individual
answer/call correctness flags and aggregate 51 answers / 46 calls / 45 both.

Seven successful dictionary lookups still yield incorrect final answers. These
include real copying errors: one changes "lasting" to "leaving", and longer
answers substitute words, repeat passages, or invent text despite receiving the
correct compiled dictionary result. This repairs the unwanted second-call
transition; it does not establish perfect answer reproduction.

## Signed-service and chain results

Single-call development passed 8/8 with eight authenticated provider calls.
The frozen single-call first-turn audit passed 4/4, producing 391, 41, 551, and
52 before the first chat boundary. The unchanged archived scorer still reports
0/4 because its 96-token decoder continues after chat-end token 4. Both receipts
are preserved; the registered archived-score gate is not silently replaced.

Frozen multi-step chains scored **0/8**, compared with **2/8** in the prior joint
run, and made eight provider calls total. This is a genuine failure independent
of the archived single-call scoring issue. For example, chain-00 emits a
malformed sorting request using `NAME`, then computes `(9 + 2) * 7 = 77` instead
of sorting first and computing `(2 + 5) * 7 = 49`. Another case exhausts its
512-token budget without a valid provider call. All frozen-chain processes
completed cleanly; an unsuccessful task is not reported as an execution crash.

The dictionary improvement does not establish a better overall checkpoint.
Changed example boundaries, optimizer groups, and backward counters prevent
isolating the cause of the chain regression from this one run. The original
checkpoints and results remain available, and this candidate is **unpromoted**.
Development chains finished at **1/8**, compared with **3/8** previously, with
17 authenticated provider calls. The sole pass is `chain-heldout-n2-000`.
Per-list-length success is 1/2 for length two and 0/2 each for lengths three,
four, and five. The dataset and evaluation policies are unchanged after the
registered run; there was no outcome-driven second training attempt.

All 128 task episodes (100 native, 12 single-call, 16 chain) and both language
suites completed cleanly. Final receipt checks verified checkpoint identity,
the original protected files, frozen evaluation pins, and process cleanup.
The GPU lease was released, with no evaluation or training processes left.

Portable receipts:

- [Full training and evaluation](verification/dictionary_replay_repair_20261109.json)
- [Dictionary transition and split audit](verification/dictionary_repair_transitions_20261109.json)

The overall registered acceptance result is false: native answers/calls/both,
both language checks, and the first-turn single-call check pass; the archived
single-call and frozen-chain gates fail. No main-branch checkpoint was replaced
or promoted.
