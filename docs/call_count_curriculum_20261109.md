# Matched call-count and operand curriculum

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
