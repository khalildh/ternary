# Fresh schema and operand diagnostic

All 64 full-model Metal episodes completed. Concrete examples eliminated
NAME-derived first calls, but neither checkpoint completed any of the fresh
chains under either chain format. The observations implicate more than a tool
name placeholder: malformed argument structure, incomplete longer lists,
unrequested calls, and incorrect binding of the multiplier also remain.
No training, checkpoint selection, or promotion occurred.

This preregistered diagnostic compares the preserved joint checkpoint from
#354 and dictionary-repair checkpoint from #355. It does not train a model,
select a checkpoint, or replace any acceptance suite. All frozen prompts,
cases, scoring code, previous checkpoints, and native/dictionary results remain
protected by file hashes. Browser and growth work is separate.

Registration SHA-256:
`fc408ef0ec38ecf62eb49f788ecaacddff2fe78b2d11c6f490e38b776a9a9f75`.
Artifacts: `build/stage1/model_call_schema_diagnostic_v1`.

## Design fixed before execution

Eight fresh tasks have two lists at each supported length, two through five.
Each runs under four conditions on both checkpoints: 64 episodes total.

| Condition | Requested behavior | Illustrative format |
|---|---|---|
| Placeholder chain | Sort, add two smallest, multiply | `{"tool":NAME,"arguments":ARGS}` |
| Concrete chain | Identical three-step workflow | `{"tool":"sort","arguments":{"a":0,"b":1}}` |
| Sort only | One sort call; return the reply | Same concrete CALL example |
| Arguments only | Copy inputs into an argument map; no call or arithmetic | Bare `{"a":0,"b":1}` |

The two chain policies differ only in their CALL example. All four conditions
use the same user data for a given task, including the multiplier. Checkpoint
pairs have byte-identical inputs, nonces, stop IDs and budgets. Execution order
is fixed by seed 20261121, with adjacent checkpoint pairs randomly ordered.
Selection uses seed 20261120 without model outcomes.

| Fresh case | Input values | Factor | Required chain answer |
|---|---|---:|---:|
| n2-000 | 14, 3 | 29 | 493 |
| n2-001 | 13, 5 | 27 | 486 |
| n3-000 | 9, 30, 11 | 24 | 480 |
| n3-001 | 16, 284, 10 | 25 | 650 |
| n4-000 | 25, 17, 16, 2 | 13 | 234 |
| n4-001 | 12, 19, 434, 9 | 23 | 483 |
| n5-000 | 8, 21, 10, 9, 2 | 9 | 90 |
| n5-001 | 7, 792, 8, 9, 5 | 19 | 228 |

All cases fit the existing provider's 2–5 item, 0–999, eleven reply-token bound.
Correct calculator operands and intermediate sums fit 0–31. For every longer
list, truncating to the first three supplied values changes the chain answer.
The concrete example's 0 and 1 never occur in the task inputs. Three-digit
distractors exercise mixed-width values without changing the provider.

Canonical input lists and both calculator operand pairs are disjoint from the
known signed TRAIN/development/frozen cases, selected native replay, and
reserved VALID operands. The exclusion inventory contains 508 calculator pairs
and 223 canonical lists. Fresh cases also have mutually disjoint calculator
pairs and lists. This is not a claim of disjointness from unknown pretraining.
TEST data is not used.

Every episode uses the unchanged full-model Metal decoder, provider binary and
signed service under the existing exclusive GPU lease. Budgets remain 512
sampled tokens, eight calls, and 1,024 context positions. Prompt lengths are
134–176 tokens; no padding or supplied call tokens are used. There is one
registered execution per cell, with no outcome-driven retries or extra cases.

## Measurement

The diagnostic counts the first attempted frame, even if malformed, rather than
silently substituting the first admitted call. Nested and unclosed attempts
remain in the attempt count. It records JSON validity, strict schema validity,
NAME-derived tool fields, argument fields, integer operand coverage, extra and
missing values with multiplicity, and authenticated admission separately.

Coverage counts integer `a`–`e` values even when another field is invalid. For
example, `a=6,b=3,op="add"` contains both requested operands but is an invalid
sort call. Complete coverage gives no execution credit. An independent argument
object can also be inspected when `NAME` makes the outer JSON invalid; this
best-effort extraction never makes the outer call valid. Duplicate fields are
not silently collapsed.

Three-of-four/five operand coverage is distinguished from the narrower case of
copying exactly the first three supplied positions. This also catches a
three-value subset that is reordered. Exact positional argument maps and extra
values are reported independently from coverage.

`canonical_exact_attempts` requires field-exact expected JSON objects, including
calculator operand positions. The imported, unchanged full-chain scorer still
accepts reversed commutative calculator operands. Attempt count, canonical
attempts, physical provider calls, signed request/reply matches, and complete
dependency success are separate measurements. Full-chain success requires all
three correct signed calls and protected replies in order, plus the correct
answer before chat end. Argument-only probes receive no call or chain success
credit.

The argument-only condition uses a bare map example, avoiding a wrapped CALL
example that would contradict its requested output. Sort-only removes later
planning; argument-only additionally removes tool selection, execution and
sorting. These controls test whether omitted values can be reproduced outside
the full workflow. They do not establish a causal attention mechanism.

Twelve focused tests passed before registration. Read-only replay of the 32
preserved chain traces reproduced joint scores 2/8 frozen and 3/8 development,
and repair scores 0/8 and 1/8. It also reproduced four NAME-derived repaired
frozen first calls, two with all operands intact. The extra-`op` case retains
both operands while failing schema validation. Non-prefix three-value coverage
and duplicate operand multiplicity have explicit regression tests.

## Interpretation and future gates

An explicitly **post-hoc** read-only supplement was added after early episodes
showed a correct leading map inside incorrect surrounding text, and duplicate
keys that made the registered strict map unreadable. It examines only the first
object/attempt, preserves duplicate key occurrences, and separately reports raw
integer-value presence and a unique exact field map. It does not search later
corrections, change any registered score, grant execution credit, run another
episode, or affect acceptance. Three supplemental regression tests passed.
In particular, strict argument-only output failure must not be equated with
inability to reproduce any input values. That condition requests no calls, but
the model may violate the instruction; such episodes cannot establish an
isolated copying-capacity failure.

This is a descriptive paired study with two cases per length. The concrete
example changes NAME, ARGS, JSON validity, and example length together; a
contrast does not isolate NAME alone. Sort-only and argument-only also change
the requested work. The examples are fresh, but the design was motivated by
previously inspected failures. No significance or universal generalization
claim is planned.

Any later candidate must preserve at least the repaired checkpoint's native
65 answers / 67 exact calls / 59 both, successful-dictionary 14 answers / 21
exact calls / 21 direct-answer transitions, and the two missing-key cases.
The original language increase limit of 0.03 and frozen chain/single-call gates
also remain required. This diagnostic does not relax or replace those gates.

## Completed registered results

Every rate below has eight cases. Operand coverage is measured independently
of the tool field and unrelated extra fields; an unreadable/duplicate-key map
does not receive coverage credit. Such a failure is not a claim that every
number was absent from the raw output. The separate post-hoc section addresses
that distinction.

| Checkpoint | Condition | NAME-derived first call | Valid first sort | All input values in first arguments | Expected attempt count | Full chain |
|---|---|---:|---:|---:|---:|---:|
| Joint #354 | Placeholder chain | 3/8 | 0/8 | 4/8 | 0/8 | 0/8 |
| Repair #355 | Placeholder chain | 6/8 | 0/8 | 3/8 | 1/8 | 0/8 |
| Joint #354 | Concrete chain | 0/8 | 1/8 | 1/8 | 2/8 | 0/8 |
| Repair #355 | Concrete chain | 0/8 | 1/8 | 2/8 | 2/8 | 0/8 |
| Joint #354 | Sort only | 0/8 | 2/8 | 1/8 | 0/8 | Not applicable |
| Repair #355 | Sort only | 0/8 | 2/8 | 2/8 | 0/8 | Not applicable |

"Expected attempt count" is exactly three closed frames for chain conditions
or exactly one for sort-only, with no orphan closing markers. It is not a
content-correctness score. No four- or five-item task in these three conditions
had a valid first sort carrying all its requested input values.

Both checkpoints scored **0/8** on the strict arguments-only response check.
Every arguments-only episode emitted CALL attempts despite the instruction not
to do so. Thus this control did **not** behaviorally isolate copying from tool
use, and its zero score is not an isolated copying-capacity measurement.

| Checkpoint | Condition | Canonical expected attempts / all attempted frames | Authenticated provider executions |
|---|---|---:|---:|
| Joint #354 | Placeholder chain | 0 / 87 | 5 |
| Repair #355 | Placeholder chain | 0 / 31 | 6 |
| Joint #354 | Concrete chain | 2 / 59 | 9 |
| Repair #355 | Concrete chain | 2 / 68 | 8 |
| Joint #354 | Sort only | 1 / 58 | 14 |
| Repair #355 | Sort only | 2 / 37 | 11 |
| Joint #354 | Arguments only | 0 / 102 | 7 |
| Repair #355 | Arguments only | 0 / 30 | 7 |

There were **472 attempted frames** and **67 authenticated provider executions**.
All 67 send/reply bindings were signature-verified. These counts must not be
conflated: rejected, malformed, nested, or incomplete attempts remain visible.
Arguments-only has no expected CALL, so its attempts earn no canonical credit.

Two concrete examples clarify why first-call validity is insufficient:

- In joint sort-only `n3-001`, the model sent a valid sort of the example's
  `0,1` instead of the requested `16,284,10`. The repaired checkpoint used the
  requested values in its first call, but both made three attempts instead of
  the requested one.
- In concrete chain `n2-001`, both checkpoints correctly sorted `13,5` and
  added the returned `5,13` to obtain `18`. The joint checkpoint then requested
  `18 * 31 = 558`; the repair requested `18 * 18 = 324`. The requested factor
  was `27`, requiring `486`. All three calls were authenticated in each episode,
  but the input-factor edge of the task was wrong. A correct final result for
  the model's emitted arguments is not a correct completion of the user's task.

## Post-hoc content inspection

The supplemental raw inspection found a correct unique first argument map in
**1/8 joint** and **3/8 repair** arguments-only episodes, inside otherwise
noncompliant output. The joint case was `n2-001`; the repair cases were
`n2-001`, `n3-000`, and `n3-001`. These are not newly awarded strict-probe passes.

Across the four longer lists, both checkpoints, and all four conditions,
**31/32** first argument objects were readable by the supplemental method.
Every readable object was missing at least one requested value, even when
duplicate field occurrences were preserved. The remaining object was
unreadable. None supplied an exact unique field map. This is 32 observations
of four matched inputs, not 32 independent tasks or a general inability claim.

The supplement is explicitly post-hoc. It leaves all registered scores and
frozen acceptance criteria unchanged, adds no episodes, and grants no execution
or chain credit for malformed output.

## Execution and decision boundary

All 64 episodes completed with return code zero, no guard stop, and no remaining
owned/group processes. Summed guarded episode time was 3,449.63 seconds
(57m30s); 25 episodes reached the 512-token budget. The longest took 101.40
seconds, within the 180-second process guard. Peak group RSS was 2,940,448 KiB;
minimum free memory was 25%. Each episode verified the actual checkpoint and
binary identities and Metal kernel execution. Final protected-pin checks passed,
and the GPU lease was released.

This rejects a **NAME-only diagnosis** and does not validate the concrete
example as a sufficient fix. It does not uniquely identify whether retraining
or a different model-facing representation would recover the full behavior:
the instruction-only controls themselves were not reliably obeyed. Before
another training repair, the next useful diagnostic is a constrained argument
representation that separates field structure, task arity, and immutable input
bindings without giving the model literal example operands to copy. It must
still test the full dependency graph and preserve the native/dictionary floors
above. No such replacement representation is claimed to be validated here.

Portable evidence:

- [Registered diagnostic results](verification/schema_operand_diagnostic_20261109.json)
- [Explicitly post-hoc raw trace inspection](verification/schema_operand_trace_detail_20261109.json)

The original frozen suites were not modified or replaced by these fresh cases.
Both historical checkpoints remain unchanged and unpromoted.
