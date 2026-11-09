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
