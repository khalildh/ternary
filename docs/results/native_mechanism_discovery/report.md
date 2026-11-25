# Native-code mechanism discovery — 2026-11-19

The broad source-code screen found a previously untraced **late delegation-book
selection path**, followed by evidence that book copying combines direct book
information with a contribution from the question-start token. These are bounded,
context-dependent findings in the full d128/L4 recurrent toy, not claims about
production M5c.

The frozen universal versions were not fully supported: book transfer passed
**9/10** scoped confirmation cases, and the head-contribution
prediction passed **5/6**. Failures are included below. No
hypothesis was weakened after confirmation to turn these into perfect scores.

## Search and controls

The screen covered **924 settings**: 77 emitted source components × six phases ×
two task families. There were 526 exact boolean no-ops and 398 executed screen
interventions: **47 completed answer changes, 312 completed unchanged answers,
37 checked multiplication overflows, and two lost donor-context alignments**.
An unchanged answer need not mean unchanged behavior or state. The full index is
[screen_index.json](screen_index.json), including every no-op and failure.

The study executed **471 interventions** in total:
398 screen jobs, two whole-program self-replays, 31 discovery follow-ups, and 40
confirmation jobs. All 18 natural cases matched the original native
program over **4,506 ticks and 773,914,512 raw scalar
comparisons**, and completed with the expected toy behavior. Both whole-program
self-replays preserved behavior and complete final state with zero changed
predicates. All 12 early-query controls also preserved complete final state and
behavior.

Twenty unit/exporter tests passed in the final combined suite
([test output](tests.txt)). Exact-state reuse was
separately compared with full fresh execution on three experiments. See
[validation](convergence_validation.json), [summary](summary.json), and the
[methods](../../native_agent_discovery.md).

## 1. A late decision changes the child's book without changing its arithmetic

A book chooses the answer-encoding table; it does not change addition. The
screen recipient asks for book B and `11 + 15`. Replaying the donor's block-1
attention-quantization predicates throughout the conversation changes both the
book and first operand. Localizing this to individual forwards separates them:

| Single intervened forward | Result |
|---|---|
| Initial `11` operand | Child receives `2 + 15`, retains book B; numerical result becomes 17. |
| Generated question-start `BOS` | Child retains `11 + 15`, receives book A; numerical result stays 26. |
| Other seven earlier forwards tested | Observed conversation and answer stay unchanged. |

The second intervention changes the parent's learned question header before
compiled actor machinery delivers that question to the child. It acts at the
**query that retrieves the book**, not by changing the original prompt token or
copying a final answer. Only donor branch booleans cross runs; all numeric
operands remain the recipient's.

Matched discovery controls separate the attributes: a same-operands/book-A donor
switches B to A and changes `label27` to `label1`, preserving the skill event at
26. A different-operands/book-B donor keeps book B and `label27` at this query.

The confirmation prediction was frozen before testing both directions on five
new actor-family pairs. It required a valid completed run, the donor book in the
target header, unchanged numerical arguments in all root-written questions, and
identical skill events. The leaf pair has no delegation header and supplies
negative controls only.

| Recipient | Requested → donor book | Header transferred | Arguments preserved | Skill events preserved | Frozen criterion |
|---|---|---|---|---|---|
| `['delegate', 7, 12, 0]` | A → B | no | yes | yes (1) | FAIL |
| `['delegate', 11, 6, 1]` | B → A | yes | yes | yes (1) | pass |
| `['nested', 9, 15, 0]` | A → B | yes | yes | yes (1) | pass |
| `['nested', 0, 12, 1]` | B → A | yes | yes | yes (1) | pass |
| `['deep', 7, 11, 0]` | A → B | yes | yes | yes (0) | pass |
| `['deep', 12, 7, 1]` | B → A | yes | yes | yes (0) | pass |
| `['chain', 2, 4, 0, 7]` | A → B | yes | yes | yes (2) | pass |
| `['chain', 1, 1, 1, 1]` | B → A | yes | yes | yes (2) | pass |
| `['siblings', 6, 11, 1, 9, 15]` | B → A | yes | yes | yes (2) | pass |
| `['siblings', 4, 10, 0, 12, 7]` | A → B | yes | yes | yes (2) | pass |

The two deep cases reach the compiled depth limit and return `UNKNOWN` in both
clean and intervened runs. Their changed headers are real behavioral changes,
but zero skill events make them **no evidence of successful arithmetic
preservation**. Their pass above is the literal predeclared criterion, with this
vacuity exposed. Final-answer-only evaluation would miss those changed decisions.

The failed transfer is retained: changing these predicates is not a universal
book-selection switch. The broader result is a localized, context-dependent
causal path from native branch choices to the content of a delegated task.
Why the boolean-only transfer fails in the remaining context is not established.

## 2. Direct book attention is not the whole book-copy mechanism

In the discovery B case, block-1 head 0 assigns about 53.4% of attention to the
original BOOK token. Head 3 assigns only 0.62% there and 84.2% to the current
question-start BOS. Nevertheless, closing head 0's entire returned output lowers
the B-versus-A logit margin by only 5.4%; closing head 3's lowers it by 91.9%.
Neither closure changes the selected book in this example. The initial guess
that the highest-BOOK-attention head is individually necessary is unsupported.

Source-level contribution tests locate head 3's large effect mainly in its
weighted **current BOS value**, not its direct BOOK value. In a matched A/B pair,
all first-layer non-BOOK cached keys and values, including BOS, are identical.
The BOS attention masses in head 3 are also close (27,659 versus 27,603 out of
32,768). Thus a value that does not itself change with the requested book can
still strongly affect how the complete program distinguishes the books.

| Discovery condition | B−A logit margin on A request | B−A logit margin on B request | Difference between requests |
|---|---:|---:|---:|
| Natural | −789,085 | 729,507 | 1,518,592 |
| Close head 0's BOOK value contribution | −161,426 | 622,467 | 783,893 |
| Close head 3's current-BOS value contribution | −678,442 | 45,631 | 724,073 |
| Close head 3's BOOK value contribution | −788,363 | 731,152 | 1,519,515 |

These are **logits, not confidence percentages**. Removing the BOS contribution
reduces this paired book contrast by about 52%, while removing head 3's direct
book contribution hardly changes it. This is evidence of context-sensitive
combination across the full computation, not proof that head 3 independently
stores the book. It does not locate the exact downstream nonlinearity or prove
an additive decomposition; shared quantization and later layers remain possible
mediators.

The frozen confirmation prediction covered the six separate cases whose
relevant child-question query is BOS (delegate, chain, siblings, both books).
It required both the head-0 BOOK effect and head-3 self-BOS effect to exceed
**10×** the head-3 direct-BOOK effect in absolute book-logit change, with aligned
prefixes and valid runs. Nesting uses different query tokens and is outside this
prediction's declared scope.

| Recipient | Δ margin: BOOK/head 0 | Δ margin: BOOK/head 3 | Δ margin: self/head 3 | Frozen 10× criterion |
|---|---:|---:|---:|---|
| `['delegate', 7, 12, 0]` | 624,784 | 1,142 | 58,842 | pass |
| `['delegate', 11, 6, 1]` | -67,589 | 895 | -710,188 | pass |
| `['chain', 2, 4, 0, 7]` | 919,037 | 3,290 | -29,008 | FAIL |
| `['chain', 1, 1, 1, 1]` | -145,871 | -2,898 | -268,065 | pass |
| `['siblings', 6, 11, 1, 9, 15]` | -147,387 | -770 | -313,572 | pass |
| `['siblings', 4, 10, 0, 12, 7]` | 600,503 | 0 | 368,434 | pass |

Signs and effect sizes vary by context. The failed 10× prediction is a genuine
failure of that threshold, not removed from the result. These tests identify
specific causal contributions to a learned delegation decision; they do not
establish that a head has one universal semantic role.

## What remains unknown

The source screen contains many other answer-changing components. They are
archived as unlocalized effects, not promoted to new mechanisms. Several overlap
previously studied operand, result-relay and late book paths. Only the delegation
header lead received the discovery/confirmation budget in this study.

The controls establish natural execution parity and scoped causal effects.
They do not make off-distribution branch replays valid arithmetic programs in
general, establish a unique algorithm, prove formal correctness of the modified
binary, or transfer these findings to a different checkpoint. Confirmation cases
are separate from the discovery cases, **not held out from model training**.

All executed outcomes, including failures and unchanged runs, are in
[runs.jsonl.gz](runs.jsonl.gz). The source/checkpoint/library identities and baseline
trace checksums are included with this report. The original training and GPU
processes were not modified; this study ran on CPU.
