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

## Entry points

`scripts/model_call_chain_data_v1.py` registers, collects and seals signed
teacher data. `scripts/model_call_chain_mix_v1.py` registers the exact joint
schedule, trains it and invokes the existing remote/language/native gates.
`scripts/model_call_chain_eval_v1.py` binds and runs the candidate on frozen and
development chains. `scripts/model_call_chain_result_v1.py` publishes the
completed checkpoint-bound receipt. Existing runs, frozen receipts and v3
conformance evidence are not overwritten.
