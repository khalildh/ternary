# Native code interventions: agent findings

Natural execution matched the original native program on 7 runs, 1,303 ticks and 223,792,856 raw scalar comparisons.

These experiments change C predicates, not donor activation values. Every outcome, including failures and nulls, is retained in [runs.jsonl](runs.jsonl).

| Run | Task | Code intervention | Answer | Correct | Completion | Changed decisions |
|---:|---|---|---|---|---|---:|
| 0 | leaf, 2, 3, 0 | natural | label2 | True | halted | 0 |
| 1 | leaf, 2, 3, 1 | natural | label23 | True | halted | 0 |
| 2 | delegate, 4, 7, 1 | natural | label0 | True | halted | 0 |
| 3 | nested, 5, 3, 0 | natural | label28 | True | halted | 0 |
| 4 | chain, 2, 3, 0, 4 | natural | label18 | True | halted | 0 |
| 5 | siblings, 1, 9, 1, 3, 5 | natural | label20 label5 | True | halted | 0 |
| 6 | leaf, 2, 3, 0 | close skill.projection / phase 2 | label8 | False | halted | 1,989 |
| 7 | leaf, 2, 3, 0 | close skill.projection / phase 1 | label2 | True | halted | 1,989 |
| 8 | leaf, 2, 3, 0 | close ffn.codes / phase 2 | label2 | True | halted | 43,278 |
| 9 | leaf, 2, 3, 0 | close actor.control / phase 0 | label28 | False | budget exhausted | 20,608 |
| 10 | leaf, 2, 3, 1 | close skill.projection / phase 2 | label8 | False | halted | 1,989 |
| 11 | leaf, 2, 3, 1 | close skill.projection / phase 1 | label23 | True | halted | 1,989 |
| 12 | leaf, 2, 3, 1 | close ffn.codes / phase 2 | label23 | True | halted | 43,275 |
| 13 | leaf, 2, 3, 1 | close actor.control / phase 0 | label28 | False | budget exhausted | 20,608 |
| 14 | delegate, 4, 7, 1 | close skill.projection / phase 2 | label1 | False | halted | 6,630 |
| 15 | delegate, 4, 7, 1 | close skill.projection / phase 1 | label0 | True | halted | 6,630 |
| 16 | delegate, 4, 7, 1 | close ffn.codes / phase 2 | label0 | True | halted | 144,294 |
| 17 | delegate, 4, 7, 1 | close actor.control / phase 0 | UNKNOWN | False | budget exhausted | 20,608 |
| 18 | nested, 5, 3, 0 | close skill.projection / phase 2 | label8 | False | halted | 11,492 |
| 19 | nested, 5, 3, 0 | close skill.projection / phase 1 | label28 | True | halted | 11,492 |
| 20 | nested, 5, 3, 0 | close ffn.codes / phase 2 | label28 | True | halted | 250,144 |
| 21 | nested, 5, 3, 0 | close actor.control / phase 0 | label4 | False | budget exhausted | 20,608 |
| 22 | chain, 2, 3, 0, 4 | close skill.projection / phase 2 | label29 | False | halted | 11,492 |
| 23 | chain, 2, 3, 0, 4 | close skill.projection / phase 1 | label18 | True | halted | 11,492 |
| 24 | chain, 2, 3, 0, 4 | close ffn.codes / phase 2 | label18 | True | halted | 250,132 |
| 25 | chain, 2, 3, 0, 4 | close actor.control / phase 0 | UNKNOWN | False | budget exhausted | 20,608 |
| 26 | siblings, 1, 9, 1, 3, 5 | close skill.projection / phase 2 | label7 label30 | False | halted | 12,155 |
| 27 | siblings, 1, 9, 1, 3, 5 | close skill.projection / phase 1 | label20 label5 | True | halted | 12,155 |
| 28 | siblings, 1, 9, 1, 3, 5 | close ffn.codes / phase 2 | label20 label5 | True | halted | 264,580 |
| 29 | siblings, 1, 9, 1, 3, 5 | close actor.control / phase 0 | (none) | False | budget exhausted | 20,608 |
| 30 | leaf, 7, 4, 0 | natural | label17 | True | halted | 0 |
| 31 | leaf, 2, 3, 0 | replay ffn.codes / phase 2 / tick 15 | label2 | True | halted | 475 |
| 32 | leaf, 2, 3, 0 | replay ffn.codes / phase 2 / tick 21 | label2 | True | halted | 372 |
| 33 | leaf, 2, 3, 0 | replay ffn.codes / phase 2 / tick 27 | label2 | True | halted | 552 |
| 34 | leaf, 2, 3, 0 | replay ffn.codes / phase 2 / tick 33 | label2 | True | halted | 236 |
| 35 | leaf, 2, 3, 0 | replay ffn.codes / phase 2 / tick 39 | label2 | True | halted | 303 |
| 36 | leaf, 2, 3, 0 | replay ffn.codes / phase 2 / tick 45 | label2 | True | halted | 352 |
| 37 | leaf, 2, 3, 0 | replay ffn.codes / phase 2 / tick 51 | label2 | True | halted | 359 |

## What each intervention establishes

- **Run 6:** The answer changed despite identical skill events: the altered code affects use of the available result. First behavioral divergence: position 7, label2 → label8 (owner 0 → 0).
- **Run 7:** Predicate decisions changed, but the complete final state was identical on this task.
- **Run 8:** Internal state changed while the observed conversation, skills and answer stayed the same.
- **Run 9:** Completion failed under the intervention; this does not isolate an answer mechanism. First behavioral divergence: position 6, PUBLISH → PUBLISH (owner 0 → 0). Control changes: `{"pstart": [7, 0], "pub": [1, 0]}`.
- **Run 10:** The answer changed despite identical skill events: the altered code affects use of the available result. First behavioral divergence: position 7, label23 → label8 (owner 0 → 0).
- **Run 11:** Predicate decisions changed, but the complete final state was identical on this task.
- **Run 12:** Internal state changed while the observed conversation, skills and answer stayed the same.
- **Run 13:** Completion failed under the intervention; this does not isolate an answer mechanism. First behavioral divergence: position 6, PUBLISH → PUBLISH (owner 0 → 0). Control changes: `{"pstart": [7, 0], "pub": [1, 0]}`.
- **Run 14:** The answer changed despite identical skill events: the altered code affects use of the available result. First behavioral divergence: position 22, label0 → label1 (owner 1 → 1).
- **Run 15:** Predicate decisions changed, but the complete final state was identical on this task.
- **Run 16:** Internal state changed while the observed conversation, skills and answer stayed the same.
- **Run 17:** Completion failed under the intervention; this does not isolate an answer mechanism. First behavioral divergence: position 7, ASK → ASK (owner 0 → 0). Control changes: `{"qstart": [8, 0], "request": [1, 0]}`.
- **Run 18:** The answer changed despite identical skill events: the altered code affects use of the available result. First behavioral divergence: position 38, label28 → label8 (owner 2 → 2).
- **Run 19:** Predicate decisions changed, but the complete final state was identical on this task.
- **Run 20:** Internal state changed while the observed conversation, skills and answer stayed the same.
- **Run 21:** Completion failed under the intervention; this does not isolate an answer mechanism. First behavioral divergence: position 7, ASK → ASK (owner 0 → 0). Control changes: `{"qstart": [8, 0], "request": [1, 0]}`.
- **Run 22:** The answer changed despite identical skill events: the altered code affects use of the available result. First behavioral divergence: position 44, label18 → label29 (owner 2 → 2).
- **Run 23:** Predicate decisions changed, but the complete final state was identical on this task.
- **Run 24:** Internal state changed while the observed conversation, skills and answer stayed the same.
- **Run 25:** Completion failed under the intervention; this does not isolate an answer mechanism. First behavioral divergence: position 9, ASK → ASK (owner 0 → 0). Control changes: `{"qstart": [10, 0], "request": [1, 0]}`.
- **Run 26:** The answer changed despite identical skill events: the altered code affects use of the available result. First behavioral divergence: position 26, label20 → label7 (owner 1 → 1).
- **Run 27:** Predicate decisions changed, but the complete final state was identical on this task.
- **Run 28:** Internal state changed while the observed conversation, skills and answer stayed the same.
- **Run 29:** Completion failed under the intervention; this does not isolate an answer mechanism. First behavioral divergence: position 11, ASK → ASK (owner 0 → 0). Control changes: `{"qstart": [12, 0], "request": [1, 0]}`.
- **Run 31:** Internal state changed while the observed conversation, skills and answer stayed the same.
- **Run 32:** Internal state changed while the observed conversation, skills and answer stayed the same.
- **Run 33:** Internal state changed while the observed conversation, skills and answer stayed the same.
- **Run 34:** Internal state changed while the observed conversation, skills and answer stayed the same.
- **Run 35:** Internal state changed while the observed conversation, skills and answer stayed the same.
- **Run 36:** Internal state changed while the observed conversation, skills and answer stayed the same.
- **Run 37:** Internal state changed while the observed conversation, skills and answer stayed the same.

## Limits

- Targeted pilot, one checkpoint, six recipient cases, one donor; not a hypothesis-free discovery screen.
- Branch closure and donor predicates can be off-distribution; a fault is not a recovered semantic rule.
- All selected source branches execute each tick. Positive counts are not sufficient evidence of behavioral influence.
- Replay changes predicate truth only, retaining recipient arithmetic including possibly negative g.
- Source-provenance labels are used during preparation; no provenance archive or graph executor is used during these runs.
