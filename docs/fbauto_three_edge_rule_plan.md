# Three-edge relation rule: pre-test plan

**Erratum after test:** the original Tern source decoded packed relation
labels with rounded integer division, so its path types were value-binned.
The [result report](fbauto_three_edge_rule_results.md) gives the corrected
typed-path outcome and preserves the original logs for audit. The table
below is the original pre-test validation observation, not the corrected
typed-path result.

The two-edge typed-path probe had **zero** raw paths to the true answer
among the first 256 binary FB-AUTO validation queries. The principal
relation graph is effectively bipartite for this purpose, so the
[three-edge Tern probe](../examples/fbauto_three_edge_rule_probe.tern)
enumerates paths with three labelled links. For each path type
`(r1,r2,r3)`, it counts training source/target pairs connected by that path
and how often they also have a direct link of the requested target role.
The integer path weight is `1024 * support / total`, with minimum support
10 and total at least 20. Scores are summed for each candidate. The
`direct1` energy adds an exact training-link indicator times 10,000 and a
bucketed target-role prior. It ranks all 3,388 entities with exact filtered
alternatives and average tie rank.

This is sparse rule learning: the path-type counts can transfer evidence to
an unseen source/target link. It does not learn entity embeddings, and it
still stores the training graph. The path count is a clue, not proof that a
query link was observed.

## Validation evidence before test

On all 1,562 binary validation queries per resplit, the fixed `direct1`
energy and frozen Tern `w2` energy scored:

| Resplit | Three-edge `direct1` MRR | Frozen `w2` MRR | True answer had a raw three-edge path |
| --- | ---: | ---: | ---: |
| 903101 | 0.5544 | 0.5425 | 1,010 / 1,562 |
| 903102 | 0.5314 | 0.5167 | 1,024 / 1,562 |
| 903103 | 0.5448 | 0.5406 | 998 / 1,562 |

The first 256 queries of split 903101 were inspected first; the 10-support
choice came from the earlier two-edge probe rather than a blind search.
All three full validation results were inspected before this plan. The
three-edge program was then extended to output test ranks without changing
graph construction, rule counts, weights, candidate energies, or tie policy.

**Primary test check:** fixed `direct1` average-tie filtered MRR must exceed
the frozen `w2` average-tie filtered MRR on the binary test queries of each
of the three resplits. Secondary checks are subject and object MRR, worst-tie
ranks if available, true-answer raw path coverage, sample exact-rank replay,
and graph/rule entry counts. No mode is selected using test labels.

The same FB-AUTO source corpus and resplits have been inspected repeatedly
in this PR, and the frozen comparison has known interim RAM test leakage
documented separately. A positive result here is a local exploratory
model comparison, **not** an independent benchmark result. RAM runs are
separate and remain fixed.
