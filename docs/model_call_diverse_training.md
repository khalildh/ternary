# Diversified signed CALL learning on Metal

The registered 64-update run taught a bounded remote-calculator workflow on
independent examples. It passed 7/8 development tasks and 4/4 preserved remote
tasks with model-sampled CALLs, real signed service execution, authenticated
protected replies and correct final answers. RAW896 and the two-update seed
were 0/8 on development and 0/4 on the preserved remote tasks. No CALL tokens
were supplied during evaluation, and there was no fallback.

The failed development case attempted a CALL but emitted malformed JSON. The
compiled parser rejected it before service execution. Supplied teacher replay
is dataset provenance; it is not included in autonomous success counts.

## Training

The source was RAW896 with its optimizer carried unchanged. The run used 48
unique signed TRAIN examples (32 original and 16 diversified), each presented
eight times, plus 128 distinct assistant/general TRAIN documents. The 512
visits contained 150,071 input positions and 101,838 supervised targets. Signed
CALL/answer masks and language masks were preserved; prompts and protected
service replies in signed examples were not prediction targets. The 16 new
examples each included a supervised chat-end token.

Each forward/backward pass used B=1 and T equal to that example's actual length,
108–898 positions. There was no packing, padding, clipping or dropped tail.
The 2,048-position threshold accumulates gradients across independent examples;
it does not combine their attention contexts. Sixty-four complete optimizer
groups were registered before launch. No intermediate checkpoint was selected.

Training completed on the full D768/L12/V179334 model on Apple M4 Pro Metal in
203.08 seconds. All 75 active SRM counters and the E-trit counter advanced by
64. The record cursor covers all 512 visits. Peak process-group RSS was
5,446,336 KiB, minimum free memory was 46%, and the guarded process exited
without leftovers. The exclusive GPU lease serialized training and inference.

Mean signed-target training losses over the eight passes were
2.25447, 0.40688, 0.18879, 0.09899, 0.06357, 0.04247, 0.02991 and 0.02640.
These compare repeated TRAIN examples while weights change during each pass;
they measure training fit, not unseen-example performance. Mixed-batch losses
are not used as a before/after learning estimate because replay documents vary.

## Evaluation

The eight development inputs and corrected chat-termination executable match
the RAW896/seed2 comparison byte for byte. Signed TRAIN operand pairs exclude
these development pairs, the preserved four remote pairs, the fixed workload
pairs and the public demonstration pairs across both operations. Language
replay comes only from the sealed TRAIN corpus. These are small, reused
development/validation sets, not a new blind benchmark.

The four preserved remote tests intentionally retain the archived decoder for
comparability. Its legacy stop rule can continue after chat-end. An additional
conservative audit cuts each trace at its first committed policy chat boundary
and verifies that the authenticated reply and correct answer came before it.
Both the archived scorer and this first-turn audit pass 4/4: 17×23 → 391,
14+27 → 41, 19×29 → 551, and 22+30 → 52. The archived
artifacts are intact. The corrected development entry also checks native-owner
and common-parser state before stopping.

Retention CE is 3.2096658774 versus RAW896's 3.2045135484; assistant CE is
1.9989479563 versus 1.9940088939. Both increases are within the unchanged
maximum delta of 0.03.

The full native VALID100 suite completed on Metal with 48 correct answers,
50 exact call sequences and 40 cases satisfying both, versus RAW896's
58/67/49. All three native gates failed. Seventy-eight cases stopped normally
under the semantic stop rule versus 90 at baseline; all 100 guarded processes
exited without execution errors. Native evaluation took 727.93 seconds, with
minimum free memory 36% and peak process-group RSS 2,328,002,560 bytes.

The remote behavior improved while native workflow retention regressed. The
registered mix had signed CALL examples and language replay, with no native
local-workflow replay. That is a concrete omission to address in a separately
registered joint training experiment; this result alone does not establish a
single cause. The fixed suites remain acceptance gates, not training inputs.
No further training or promotion follows automatically from this run.

## Scope and evidence

This candidate remains unpromoted. This run establishes bounded calculator
CALL behavior through a signed local service; it does not establish all-skill
learning, concurrent actor coordination, a sort→add→multiply chain, cross-host
execution or TLS. It is not the complete 4,000-examples-per-skill curriculum.

The common CALL registry still exposes only calculator add/multiply with inputs
0–31. A model-origin sort path needs a separately versioned parser, packet and
stream binding. The current stream caps outbound bodies at 64 bytes: the
supplied sort request for [9,2,5] fits at 56 bytes, while [10,20,31] requires
68 bytes and three three-digit items require 80. The service admits requests
up to 256 bytes. Any expanded outbound binding must retain the separate
compiled 64-byte receive limit and transport budget. That prerequisite is
separate from both the supplied service conformance and this learning result.

The immutable registration SHA-256 is
`7aa996f49d424a0ced6c231815b7f4105247029da98147bd40b94dbeb0a3acca`.
The candidate is `runs/stage1-signed-call-diverse-training-v1/step_64`.
Local artifacts are under `build/stage1/model_call_diverse_training_v1`.
Portable evidence is in
`docs/verification/model_call_diverse_training_registration_20261109.json` and
`docs/verification/model_call_diverse_training_20261109.json`.

Reproduction entry points are `scripts/model_call_diverse_train.py` for the
registered order, training and unchanged gates; `scripts/model_call_first_turn.py`
for the additional archived-turn audit; and `scripts/model_call_training_receipt.py`
for final checkpoint-bound results. The frozen native runner's internal arm name
is `seed2`; its plan, command receipts and file hashes bind the actual step_64
candidate, and the portable report labels it accordingly.
