# Learned discrete memory with Tern value sharing

This is a Tern-native follow-up to the [factorized N-way memory experiment](https://github.com/khalildh/ternary/blob/codex/sparse-associative-memory/experiments/sparse_associative_memory/factorized_nway_energy_report.md) on the other experiment branch. It tests whether a **learned** memory can keep exact reusable states and still return every correct completion. The learner, model, exhaustive checker, and both retrieval modes are implemented in [one Tern program](../examples/learned_value_memory16.tern). The compiler is invoked through its Python entry point; Python does not train or query the model.

## Task and learner

Each association has **16 binary roles**. A hidden rule contains eight disjoint signed pair constraints: for each learned pair `(i, j)`, the two bits must either match or differ. A seed selects the pairings and signs. Every rule has 256 valid states out of 65,536 possibilities. The data generator samples 64 distinct valid states per seed; the learner sees only those positive states, not the rule or any negative labels.

The learner searches the 120 possible pairs and both signs, greedily choosing the pair with the fewest violations among the examples, then removes its two roles. After eight choices it has an eight-clause model. The search space and number of clauses are supplied in advance. This is **structure learning in a restricted hypothesis class**, not a general text memory or a learner of arbitrary N-way associations.

Each clause is a small integer code. Four codes fit in one integer, so the retrieval model passes two packed integers to a Tern `sup fn`. The 16 binary roles are packed into four base-16 superposed arguments. `sup find` returns every state satisfying the learned clauses and the cue. The diagram mode shares identical integer/Boolean intermediate values; dense lanes are the comparison path. The retriever does not consult the 64 training IDs.

Tern's `%` is a **balanced remainder**, and `<<` is a ternary shift. The program explicitly extracts nonnegative base-2, base-16, and base-512 digits; using ordinary `% 2` as a binary bit would give wrong answers.

## Results

The program ran five seeds (`11, 23, 37, 53, 71`), each with a different hidden rule and training sample. It verified each returned set against the rule over **all 65,536 states**, checked for duplicate answers, and checked the 192 valid states withheld from training. It swept all 16 possible four-role cues per seed, both exact and with one allowed observed-bit error: **160 cue-set checks** in total.

| Test | Result across five seeds |
|---|---:|
| Learned clauses from 64 positives | 8/8 on every seed |
| Held-out valid states recovered | 192/192 on every seed |
| False positives among invalid states | 0 |
| Uncued return-all | 256/256, no duplicates |
| Four-role cue | 16/16, no duplicates |
| Four-role cue with one corrupted bit, allowing one error | 80/80, no duplicates |

With fewer examples, the learner recovered all eight clauses on **4/5 seeds with 8 examples**, and **5/5 with 16 examples**. With two examples it recovered 0–4 clauses. Thus the exact results require enough evidence even in this simple class. An exact lookup of the 64 training states would return only 64 of the 256 valid states on an uncued query; this model proposes and correctly returns the other 192.

The native timings below are medians of 21 calls per seed, and the table gives the median across seeds. Times include `sup find` output enumeration but exclude training and correctness checks.

| Query | Candidates | Answers | Diagram | Dense lanes |
|---|---:|---:|---:|---:|
| All roles open | 65,536 | 256 | 325 µs | 947 µs |
| Four roles fixed | 4,096 | 16 | 212 µs | 227 µs |

The all-open query was about **3× faster** with value sharing on this machine. When the cue reduces the search to 4,096 candidates, the two modes are close. Tern does not expose a per-query count of internal diagram nodes here, so the timing is evidence of a benefit, not a measured count of merged nodes. Each clause outcome is discrete, allowing different assignments to reach identical intermediate values. Returning every answer still has a cost proportional to the number of answers.

For a concrete seed-11 query, fixing the first four roles to `1010` returned 16 full states, including `1010101001001001`, `1010101011001101`, `1010101001101000`, and `1010101011101100`. The noisy-cue query changes one of those four observed bits and asks for all states within one observed-bit error; it returned the correct 80 states.

## Reproduce and limits

Run from this branch (`codex/tern-learned-value-memory`, based on Tern commit `c659ec71`):

```bash
TERN_COMPILER=python uv run python -m tern.compiler examples/learned_value_memory16.tern --run
```

The exact run output is saved in [learned_value_memory16_results.txt](../examples/learned_value_memory16_results.txt). The `TERN_COMPILER=python` setting selects the compiler frontend because the self-hosted `ternc` failed on a standard-library source line in this checkout. The experiment itself uses Tern code and its native runtime.

This establishes that discrete learned constraints **can** combine exact recovery of unseen states with useful value sharing on a structured synthetic task. It does not show that the same approach learns arbitrary associations or language; those would need a more expressive learner and an evaluation where the rule family is not given in advance.

The [shared-cue pair baseline](learned_value_memory_fair.md) tests this restricted learner on the earlier parity and copy tasks. It performs well on copy and fails to learn the higher-order parity rules. The subsequent [higher-order Tern experiment](learned_value_memory_higher_order.md) tests a signed discrete version of the saved learned factors and recovers those parity rules.
