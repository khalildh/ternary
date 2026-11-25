# WikiPeople-n: contrastive weights and an arity gate

The [first WikiPeople-n probe](wikipeople_nary_sparse_probe.md) found that
qualifiers help on some higher-arity facts but hurt when a fixed overlap
rule applies them to all facts. This follow-up tests two alternatives in
Tern: integer contrastive weights and a validation-selected gate. The
official WikiPeople-n source split, arity ≥3 filter, tail target,
role-specific candidate domain, and average-tie metrics are unchanged.
This remains a **diagnostic protocol**, not the official filtered all-entity
leaderboard evaluation.

## Training and selection

The [Tern program](../examples/wikipeople_nary_contrastive.tern) separates
training facts deterministically by row index modulo five: 28,436 facts
build the fitting memory and 7,110 are held out for contrastive updates.
Every candidate tail gets four integer features: bucketed role frequency,
matching head, strongest overlap with one training fact sharing that head,
and strongest overlap with any training fact. Separate weight vectors serve
three-role facts and facts of arity four or higher.

For each held-out training fact, a perceptron compares its correct tail
with the highest-scoring incorrect tail and updates by their feature
difference. Initial weights are `[1, 8, 2, 0]`; four epochs use integer
updates clamped to ±32. Official validation facts select an epoch. **All
trained epochs scored worse than epoch zero on validation**, so the chosen
vector remained the initial, untrained weights. This is a failed training
attempt, not evidence that contrastive learning in general is unsuitable.

Separately, the program builds the sparse index from **all 35,546 training
facts** and scores validation with head-only, joint head-and-qualifier,
any-role overlap, and the selected contrastive scorer. It chooses one
scorer for three-role facts and one for arity ≥4, maximizing validation
reciprocal-rank sum in each group. The resulting gate is **head-only for
three roles, joint for four or more**. Validation labels select the gate;
test facts are consulted only afterward. No ranks are combined at query
time: each query uses one scorer.

## Held-out result

![Validation-selected gate on WikiPeople-n](../examples/wikipeople_nary_gate_summary.png)

| Scorer | Test MRR | Test Hits@1 | Test Hits@10 |
| --- | ---: | ---: | ---: |
| Head-only | 0.252 | 17.7% | 38.3% |
| Joint everywhere | 0.251 | 17.0% | 38.8% |
| Selected contrastive vector | 0.226 | 13.3% | 37.8% |
| **Validation-selected gate** | **0.261** | **18.5%** | **38.8%** |

The gate improves test MRR over head-only by **0.0091** (about 3.6%
relative). A paired 2,000-resample bootstrap over the 4,264 test facts
gave a 95% interval of **0.0059 to 0.0121** for that difference. Facts can
share entities, so this describes fact-level variation rather than
independent-entity uncertainty. The gain comes from the arity-four and
arity-five subsets; the three-role scorer is exactly head-only. The
summarizer verifies every control rank against the prior Tern probe.

This is a real improvement on the **local diagnostic**, not a published
benchmark win. The candidate domain still contains only tail values
observed for the same role in training, so unseen targets cannot be
predicted and the score cannot be compared directly with official
all-entity filtered MRR. The gate uses the same sparse index, but the
measured 0.45 ms/test-query Tern Python-backend timing includes computing
all four scorers for audit. It is not isolated production latency or
measured resident memory.

## Implication

The failed perceptron shows that these four global features and this hard
negative update are insufficient. The gate demonstrates one useful
conditional choice: arity. A stronger learner would estimate qualifier
reliability by predicate and role, regularize sparse roles, and score a
single candidate energy. It should test candidate recall separately and
move to official all-entity filtered ranking before any leaderboard claim.

## Reproduce

Prepare WikiPeople-n as in the [first probe](wikipeople_nary_sparse_probe.md#reproduce),
then run from the repository root:

```sh
TERN_COMPILER=python uv run python -m tern.compiler examples/wikipeople_nary_contrastive.tern --run -- /tmp/tern_wikipeople_nary_probe 19456 > examples/wikipeople_nary_contrastive_results.txt
uv run python examples/summarize_wikipeople_nary_gate.py examples/wikipeople_nary_contrastive_results.txt examples/wikipeople_nary_sparse_probe_results.txt --output examples/wikipeople_nary_gate_summary.json
```

The [raw Tern ranks](../examples/wikipeople_nary_contrastive_results.txt),
[summary JSON](../examples/wikipeople_nary_gate_summary.json), and
[plot](../examples/wikipeople_nary_gate_summary.png) are committed. Dataset
files remain outside the repository.

A [factorized cue–tail memory follow-up](wikipeople_nary_factorized_counts.md)
tests sparse count factors and filtered all-entity tail ranking.
