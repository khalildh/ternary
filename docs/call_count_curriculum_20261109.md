# Matched call-count and operand curriculum

The completed candidate improves fresh matched task success from 0/24 to 22/24
and obeys the requested call count and explicit stopping in all 24 cases. It
remains **unpromoted**: native answers/both regress from #355, two fresh tasks
fail, and the original frozen chain/single-call gates do not all pass.

This is one separately preregistered Stage 1 run after #356. It targets complete
operand binding, requested call counts, and stopping after the final answer.
It is an additive supervised intervention, not a claim that these are the only
causes of the earlier failures or that this small experiment is the full
4,000-example-per-skill curriculum.

All 1,395 unique records and 2,179 visits from #355 remain byte-identical, with
the same relative visit order. This preserves its 1,026 native replay records,
including standalone dictionary positives, and 257 language documents. The run
starts separately from RAW896 with carried optimizer state and unchanged
learning rate/settings. No earlier checkpoint is overwritten. Forty-eight new
examples receive eight presentations each, interleaved using a fixed seed.
The first deterministic schedule whose whole-example accumulation ends without
a partial update is registered. More input tokens and updates are expected;
this is not a matched-budget causal comparison.

Sixteen fresh TRAIN value groups (four each of lengths two through five) each
produce three examples: zero calls to copy the original values, one signed sort
call, and sort → add → multiply through three signed calls. They share exactly
the same tool-enabled system policy. User instructions specify the requested
work and count. Every final answer explicitly supervises chat-end. Full four-
and five-value arguments are supplied, including duplicates supported by the
existing ABI. For longer lists, omitting the trailing minimum changes the chain
answer. No literal example operands appear in the shared system prompt.

Eight additional value groups (two per length) produce 24 held-out tasks with
the same matched contrast. Selection excludes known earlier signed and replay
operands, frozen and VALID operands, and #356 diagnostic operands. Canonical
input lists and commutative calculator pairs are mutually disjoint across all
24 new groups. No TEST token data is read. This does not establish disjointness
from unknown pretraining text.

The 32 positive-call TRAIN episodes are captured on the full Metal model using
the unchanged v3 compiled service ABI. Their 64 signed request/reply exchanges
must verify signatures, request bodies, exact results, protected arena spans,
packet circuits, admission traces and final ledger state. The teacher driver
only generalizes the existing three-call capture loop to one or three calls;
production decoding and tool implementations are unchanged. Sixteen zero-call
examples are exact-copy references, not service captures. Prompts and every
protected reply are masked. Only policy calls, final answers and chat-end are
supervised. Each whole example uses its own fresh context at its actual length;
there is no padding, packing, clipping or 8K expansion.

The full candidate and #355 checkpoint will each run all 24 fresh held-outs.
Success requires the exact requested number of valid calls, all task operands,
authenticated matching replies, correct dependency order and answer, and an
explicit chat-end. Zero-call success requires the exact original-order CSV with
no call attempts or executions. One-call success requires one exact sort and
its exact CSV answer. Three-call scoring imports the unchanged frozen chain
scorer, with additional strict attempt-count and termination checks.

Promotion requires all 24 fresh cases, the original frozen chain and single-
call gates, native VALID100 at least 65 answers / 67 exact calls / 59 both,
successful dictionary answers at least 14/21, exact dictionary calls and direct
answer transitions 21/21, preservation of both missing-key cases, and both
language CE increases no larger than 0.03 from RAW. The archived single-call
scorer and its known continuation behavior remain unchanged; its first-turn
score is reported separately. There is one final candidate, no outcome-driven
retry, no automatic promotion, and no frozen prompt/scorer/ABI edits.

## Registration and verified data

Data registration:
`2f7f359bc9c2ba8cd565e2276bdfe4ad5c6f27c4a8067ebcf64376a8c7cff98c`.
Training registration:
`e46cff50778f7cfad3eac368b54b0ab47ec9a1a8d9147b9d8835cd597ebcfd8a`.

All 32 signed teacher episodes completed cleanly; their 64 request/reply pairs
passed the capture audit. The 48 new examples contain 1,888 supervised targets
and use 132–253 input positions each. All 48 chat-end targets are supervised;
all protected reply targets are masked. Sixteen focused tests passed.

The registered run has 1,443 distinct examples, 2,563 visits, 632,396 input
positions, 310,523 supervised targets and 272 optimizer updates. It adds 71,536
positions and 34 updates to #355. The first structural insertion schedule
(seed 20261123) completed without a partial accumulation group. Training uses
all prior replay examples plus the new contrast; its full context range remains
26–1,192 positions. The candidate destination is
`runs/stage1-call-count-curriculum-v1/step_272`.

The [portable registration and capture audit](verification/call_count_registration_20261109.json)
records the selected groups, policies, signed reply bindings and acceptance
thresholds before candidate evaluation.

## Completed training

All 272 updates and 2,563 visits completed in 1,232.38 seconds (20m32s), averaging
513.15 input positions/s and 251.97 supervised targets/s. The native reader
verified all 1,443 whole examples. All 75 SRM counters and the Etrit counter
advanced by exactly 272. The guard recorded Apple M4 Pro Metal execution,
5,704,595 kernel-dispatch log entries, no CPU fallback and no leftover children.
Peak process-group RSS was 5,001,968 KiB; minimum free memory was 28%.

The first/eighth presentation losses for the new TRAIN examples were:

| Requested calls | First | Eighth |
|---|---:|---:|
| Zero, original-order copy | 0.97222 | 0.01169 |
| One, sort | 0.86415 | 0.01100 |
| Three, sort/add/multiply | 0.68468 | 0.00336 |

These are teacher-conditioned training losses, not autonomous success rates.
The evaluation uses no supplied calls or answers. The candidate ABI, tokenizer,
and all non-checkpoint descriptor pins match #355.

The trainer implements integer/fixed-point reference semantics with a ternary
embedding/head. Other projection matrices have int16 masters and int8 compute
copies; this is a hybrid model, not a claim that every parameter is a trit.
Metal kernels use floating-point matrix units for bounded integer calculations
and corrected floating-point estimates in selected integer helpers. See
`examples/hybrid_int_kernels.tern` and `docs/integer_hybrid.md`; saying that no
floating-point GPU instructions execute would be inaccurate.

## Completed autonomous evaluation

All 176 task episodes and both language suites completed on the full Metal
model. This comprises 100 native episodes, 12 signed single-call episodes,
16 original frozen/development chains, and 48 fresh matched episodes (24 each
for #355 and the new candidate). The new candidate received no supplied calls
or answers. Frozen prompts, cases, budgets, scorers and compiled ABI are intact.

| Fresh matched task | #355 | New candidate |
|---|---:|---:|
| Zero calls: copy input order | 0/8 | 8/8 |
| One call: sort | 0/8 | 7/8 |
| Three calls: sort/add/multiply | 0/8 | 7/8 |
| Total full success | 0/24 | 22/24 |
| Exact requested count, valid call schemas | 2/24 | 24/24 |
| Explicit chat-end | 17/24 | 24/24 |

The new candidate makes exactly 32 authenticated tool calls across these tasks
(8 one-call cases plus 8 three-call cases). Its first sort includes all original
operands and matches the signed request/reply in 15/16 call-bearing cases, versus
6/16 for #355. All eight three-call cases construct the correct initial sort,
including both four-value and both five-value lists. Success across all three
requested counts by list length is 6/6 for length two, 5/6 for length three,
6/6 for length four and 5/6 for length five.

The two failures remain substantive:

- For `[22,1,23]` with multiplier 30, the model correctly sorts to `1,22,23`,
  then adds 1 and 23 instead of 1 and 22. It correctly follows its erroneous
  sum with `24 * 30`, returning 720 instead of 690. Count control is correct;
  selecting the required operands from the returned result is not.
- A five-value standalone sort omits the value 2. It makes one valid signed
  request and returns `9,9,27,96` instead of `2,9,9,27,96`.

These are eight matched value groups, with three related tasks per group, and
share the TRAIN prompt template. They do not establish broad instruction or
workflow generalization. The additive run also changes total training positions
and optimizer grouping; the contrast does not isolate one causal mechanism.

| Original evaluation | #355 | New candidate |
|---|---:|---:|
| Frozen three-call chains | 0/8 | 2/8 |
| Development three-call chains | 1/8 | 4/8 |
| Development single calculator calls | 8/8 | 8/8 |
| Frozen single-call first-turn audit | 4/4 | 4/4 |
| Frozen single-call archived scorer | 0/4 | 0/4 |

The archived single-call decoder/scorer continues after chat-end. Both its
unchanged score and the separate first-turn audit remain in the receipt;
first-turn successes do not silently replace the original gate.

## Retention and promotion decision

| Native VALID100 metric | RAW896 | #355 | New candidate |
|---|---:|---:|---:|
| Exact final answers | 58 | 65 | 62 |
| Exact call sequences | 67 | 67 | 68 |
| Both | 49 | 59 | 56 |
| Stopped | 90 | 98 | 99 |

The improved case is `sort.uniq`. Four previously correct answers regress despite
correct call sequences: a reversed list duplicates an element, maximum returns
two copies of 800 instead of one, big-integer addition drops a digit, and a
comparison reports `gt` instead of `lt`. The lower answer score is not solely
punctuation or equivalent-answer formatting.

Dictionary gains are preserved: 14/21 exact successful-lookup answers, 21/21 exact
calls, 21/21 direct answer transitions after the forced reply, and both missing-
key cases unchanged. The user-requested in-model filesystem subscore is unchanged:
4/8 exact answers and 2/8 exact call sequences/both. All 16 issued filesystem
operations succeed; incomplete write payloads and extra model-generated calls
remain. These are session filesystem operations, not physical disk access.

| Language suite | New CE | Increase from RAW | Limit |
|---|---:|---:|---:|
| Retention | 3.220557 | 0.016043 | 0.03 |
| Assistant | 2.003325 | 0.009316 | 0.03 |

Both language gates pass. The older RAW-relative native gates pass, but the
preregistered #355 preservation floors (65 answers and 59 both) fail. Fresh full
success is 22/24 rather than the required 24/24; frozen chains remain below 8/8.
The combined acceptance result is false. The candidate is preserved for study,
with no promotion, replacement of an earlier checkpoint, or second training run.

Checkpoint SHA-256:
`c830652494ed957d395d0eaa9e0c6b8b29fa43b9de32104acaff4649b1eaddb4`.
Descriptor ID:
`cdcd34fbf5b863e0d106dbea9e059ac4756a02f1cf8688f8bf2fdb0c65503f65`.

Portable evidence:

- [Full training and autonomous evaluation receipt](verification/call_count_curriculum_20261109.json)
- [In-model filesystem subscore and traces](verification/call_count_filesystem_20261109.json)
