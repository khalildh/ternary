# Signed chain training with native and language replay

The preceding v3 study executed all eight supplied sort → add → multiply
workflows, but RAW896 and the step_64 calculator candidate both completed zero
autonomous chains. This experiment adds real signed chain teacher traces and
native-workflow replay to the training input. It is a new bounded experiment,
not a changed-data resume of step_64 or the complete 4,000-per-skill curriculum.

## Data and supervision

The fresh chain set has 64 TRAIN examples, sixteen each for lists of two,
three, four and five integers. A separate development set has two examples per
length. The deterministic selection reserves development first and applies
forced-zero/duplicate variants to TRAIN. It also includes mixed decimal widths.
Both arithmetic operand pairs in every chain are excluded across operations
from the frozen chain pairs, single-call holdouts, existing single-call
development and the new chain development set. Original frozen list values
are excluded as complete sort tasks. TRAIN chains do not overlap native
VALID100 calculator operand pairs or canonical sort lists.

The earlier CPU feasibility exercise supplied no new signatures or training
files. Every new TRAIN episode instead runs the full RAW896 model on Metal,
supplies three CALLs, obtains three actual signed service replies, and captures
the final answer plus chat-end. The separate
`actor_model_provider_chain_teacher_v1.tern` follows the existing answer-tail
capture pattern. It permits an explicitly captured inter-call fixture but the
registered cases use an empty fixture; the former one-dot-after-every-reply
conformance entry is unchanged.

Sealing verifies all three authenticated requests against the task, all three
protected reply spans, capability/ticket scope and closure, and the order of
later CALLs after earlier replies. Captured packet inputs are also replayed
through the exported sparse integer graph. The captured answer and its chat-end
must match the registered tokens and committed policy traces.

The target mask supervises the three CALL spans and the final answer including
chat-end. It masks the entire prompt, all protected replies and every supplied
inter-call fixture. Targets are shifted once for next-token prediction. The
test suite explicitly covers nonempty masked fixtures, span overlap and a
missing terminal chat-end.

## Joint schedule

The source is RAW896 with its optimizer state carried forward. Existing RAW896,
seed_2 and step_64 bytes are checked and preserved. The registered mix contains:

- 64 fresh signed chains, presented eight times each.
- 48 existing signed single-call examples, presented eight times each.
- 1,024 distinct native TRAIN records across eleven skill groups, each used once.
- At least 256 distinct assistant/general TRAIN documents, each used once.

Replay preserves the original masks and whole documents. Native selection
excludes VALID document identities and reserved numeric operands, including
the new chain development set. Language selection excludes documents used in
the preceding calculator experiment. Additional whole language documents may
complete the final optimizer group; the exact count and order are registered
before launch. They are distinct real documents, not repeated filler.

Every forward/backward pass has B=1 and T equal to that record's actual length.
The existing native trainer accumulates gradients across complete independent
examples until the 2,048-position update threshold is reached. Attention never
crosses records. There is no packing, padding, clipping, dropped tail or
optimizer reset. The final update count follows from the sealed order; only
that final checkpoint is evaluated.

The sealed schedule has 238 updates and 2,177 visits to 1,393 unique records,
covering 560,860 input positions and 295,361 supervised targets. Actual sequence
lengths range from 26 to 1,192. It selects 94 big-integer replay records and
93 from each of the other ten native groups. One additional whole language
document closes the final optimizer group, giving 257 distinct language
documents. No records were dropped.

The 64 signed teacher episodes passed the complete audit: 192 exact requests,
192 authenticated protected replies and 64 supervised chat-end tokens. Their
unique dataset has 5,264 targets. Its manifest SHA-256 is
`14103c8308a8fd5a3be967c328ef1657a7b599fd8a1d6771e93d45012d9190df`.
The joint training registration SHA-256 is
`8ce4c0c9e3979faec5ac65181da422bd734865165676cadaf5c901e44d797971`.
The portable registration is
`docs/verification/model_call_chain_registration_20261109.json`.

Training completed on Apple M4 Pro Metal in 877.32 seconds. All 2,177 visits
and 238 optimizer groups matched the registered order and position counts.
All 75 active SRM counters and the E-trit counter advanced by 238. Peak
process-group RSS was 5,145,136 KiB; minimum free memory was 40%. The guard
confirmed Metal execution with no CPU fallback and no leftover processes.
Protected source, prior checkpoint and frozen evaluation files remained intact.

Mean chain-target TRAIN loss over the eight passes was 1.05022, 0.32106,
0.23288, 0.20969, 0.13292, 0.10512, 0.10183 and 0.09228. Single-call TRAIN
loss went from 1.16094 to 0.02299. These are fits to repeated TRAIN examples;
native/language replay documents differ across passes, so their losses are not
used as a before/after learning measure.

The candidate is `runs/stage1-signed-chain-joint-v1/step_238`. Its checkpoint
SHA-256 is `41028ecddfb2ef5d7b765ab87c48b11b7e3bba734bc176deacf07eee25b6f8b5`;
its signed descriptor is
`f7685d8fa9a5de701712ed0974d0eee0adb226dd97e5caf474fc1d06683a2085`.

## Preserved evaluation and promotion policy

The unchanged frozen gates require all eight remote chains, all four
single-call tasks, native VALID100 counts of at least 58 correct answers,
67 exact call sequences and 49 satisfying both, and language CE increases of
at most 0.03 on each existing language suite. The archived single-call decoder
is preserved and receives an additional first-committed-turn audit. A later
post-boundary call or answer cannot qualify through that audit.

Frozen chain prompt, nonce, budget and stop arrays are copied byte for byte
from the v3 study, using its same autonomous executable and acceptance logic.
Chain acceptance requires all three signed requests and protected replies,
correct ordering, and a correct final answer before the first committed chat
boundary. The fresh eight-case chain development set and existing single-call
development set are diagnostic. They do not select an intermediate checkpoint.

Full-model training, inference and signed numeric service execution retain the
exclusive GPU guard. A new candidate remains unpromoted; passing this bounded
study does not itself authorize promotion or establish general actor planning,
cross-host transport, or the full requested skill curriculum.

## Autonomous results

The frozen chain score is **2/8**, versus 0/8 for both RAW896 and the preceding
calculator step_64 candidate. The fresh chain development score is **3/8**.
Each suite made nineteen actual signed service calls. All sixteen guarded
episodes completed cleanly. No CALL tokens or fallback were supplied.

The successful frozen cases were chain-00 (`[9,2,5]`, factor 7, answer 49)
and chain-07 (`[0,0,9]`, factor 2, answer 0). Each passed the full three-request,
three-protected-reply and final-answer-before-boundary acceptance check. The
fresh development breakdown was 2/2 for length two, 1/2 for length three, and
0/2 each for lengths four and five. These are small diagnostic samples, not a
general length-scaling benchmark.

Observed failures include incorrect arithmetic operands after a correct sort,
duplicate JSON fields, missing contiguous sort fields, rejected out-of-range
calculator operands, and incomplete workflows. For example, chain-01 correctly
sorted `[8,1,3]` but added `1+8`, then multiplied the returned 9 by 4 and answered
36 instead of 16. The service correctly executed the model's wrong request.
In chain-02 the model repeated the top-level `tool` key; no service call was
admitted. These distinguish policy-generation errors from the working compiled
runtime demonstrated by supplied conformance.

Single-call development passed **8/8**, versus 7/8 for the prior candidate.
The preserved four single-call episodes all issued the correct signed request
and answered correctly before their first committed chat boundary: 391, 41,
551 and 52. The first-turn audit therefore passes **4/4**.

The unchanged archived single-call scorer reports **0/4**. Its legacy decoder
continues after chat-end token 4 to the 96-token limit, and later policy output
contaminates its answer extraction. Chat boundaries occur at sampled indices
26–27, after the correct answers. Both results are retained: the first-turn audit
documents correct single-turn behavior, while the registered archived-scorer
gate still fails. No gate or decoder was silently changed for this candidate.

Language retention CE is 3.2205817720 versus 3.2045135484, an increase of
0.0160682236. Assistant CE is 2.0035686606 versus 1.9940088939, an increase of
0.0095597666. Both pass their unchanged maximum-delta thresholds of 0.03.
The candidate remains unpromoted because the required frozen chain score was
not reached, independently of the archived single-call scoring issue.

Native VALID100 completed with **51 answers / 46 exact call sequences / 45
both**, versus RAW896's **58 / 67 / 49**. All three native retention gates
failed. Eighty-two cases reached the semantic stop condition, versus 90 at
baseline. All 100 processes exited cleanly; evaluation took 729.09 seconds,
with minimum free memory 36% and peak process-group RSS 2,334,851,072 bytes.

The complete receipt is
`docs/verification/model_call_chain_joint_20261109.json`. It retains both
single-call scorers, all frozen/development chain results, native and language
gates, checkpoint identity, training checks and artifact hashes. The result is
not promoted, and neither the frozen gates nor prior results were changed.

## Observed dictionary transition gap

A post-run, read-only audit reproduced a specific correspondence between the
sealed replay labels and native validation behavior. The 93 dictionary replay
rows contain 62 missing-key-only `dictionary.lookup` examples and 31
`dictionary.compare_known_and_missing` examples. All 31 successful
`<|dict_done|>` transitions supervise another `<|define|>` as the next token.
Zero rows teach a standalone successful lookup to proceed directly to its
answer. All 93 missing-result transitions instead supervise an answer token.

There are 23 dictionary cases in VALID100: 21 successful lookups and two
missing-key lookups. For all 23, the first call's token/role span and its
scope/status are identical to RAW896, including the forced reply. Immediately
after every one of the 21 successful replies, step_238 emits another policy
`<|define|>`. After each of the two missing replies, it emits the same first
answer token as RAW896 instead.

The successful-lookup subset loses all 21 exact-call-sequence passes. The
remaining 79 cases retain the aggregate exact-call count of 46, although that
does not establish identical case-by-case behavior. This is an observed
data/behavior match, **not a causal intervention**. It identifies a concrete
coverage gap for a later holdout-disjoint retention-data repair; this run,
checkpoint, dataset and gate results remain preserved.

The audit entry point is
`scripts/model_call_dictionary_transition_audit_v1.py`; its per-record and
per-case evidence is
`docs/verification/model_call_dictionary_transition_20261109.json`.

## Entry points

`scripts/model_call_chain_data_v1.py` registers, collects and seals signed
teacher data. `scripts/model_call_chain_mix_v1.py` registers the exact joint
schedule, trains it and invokes the existing remote/language/native gates.
`scripts/model_call_chain_eval_v1.py` binds and runs the candidate on frozen and
development chains. `scripts/model_call_chain_result_v1.py` publishes the
completed checkpoint-bound receipt. Existing runs, frozen receipts and v3
conformance evidence are not overwritten.
