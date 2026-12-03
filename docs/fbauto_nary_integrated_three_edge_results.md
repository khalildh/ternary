# Integrated sparse rules in the full FB-AUTO n-ary scorer

The [pre-run plan](nary_integrated_three_edge_plan.md) fixed a 17th integer
energy in the [Tern program](../examples/nary_integrated_three_edge_probe.tern).
It learns cue-pair weights for multi-cue roles and support-excluded
three-link relation rules for one-cue roles from the same training
associations. Validation chooses **one** energy per query kind/role; ranked
lists are never combined. Every query is ranked against all 3,388 entities
with exact filtered alternatives.

The [audit](../examples/summarize_nary_integrated_three_edge.py) checked
every original 16 rank column against the prior aligned-pair program on all
8,895 validation and 8,564 test queries of each resplit. All columns matched
exactly. It also checked the new mode against every standalone binary rule
rank, 1,562 validation plus 1,528 test per split, with no mismatch. Thus the
new model changes the **available energy and validation selection**, not
the old scorers' values.

| Resplit | Aligned-pair full test MRR | Integrated full test MRR | Difference | Integrated worst-tie MRR | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| 903101 | 0.8701 | **0.8717** | +0.0016 | 0.8689 | +0.0008 to +0.0024 |
| 903102 | 0.8625 | **0.8668** | +0.0044 | 0.8649 | +0.0027 to +0.0061 |
| 903103 | 0.8688 | **0.8723** | +0.0035 | 0.8702 | +0.0021 to +0.0050 |

The paired intervals resample whole test statements 2,000 times within each
resplit. Validation selected the new rule on 771, 1,528, and 1,528 of the
8,564 test queries respectively. All selected rule queries have arity two.
Four-role and five-role ranks remain unchanged; the full-score gain comes
from the weaker binary slice. This is one integrated variable-arity
**retrieval** system, but the newly learned rule itself is still a binary
relation rule. It does not solve arbitrary n-ary factor learning.

The support-excluded rule maps have 22, 30, and 18 entries after roughly
0.8 million training path visits; the exact directed principal-link sets
have about 5,600 entries. The program additionally retains pair maps,
training facts, filters, graph adjacency, and validation/test records. These
entry counts are not resident-memory bytes. Full all-entity ranking remains
the dominant query cost, and the current implementation is an experiment,
not an optimized index.

The [summary](../examples/fbauto_nary_integrated_three_edge_summary.json)
and three compressed full [logs for seeds
903101](../examples/fbauto_resplit_903101_integrated_full.log.gz),
[903102](../examples/fbauto_resplit_903102_integrated_full.log.gz), and
[903103](../examples/fbauto_resplit_903103_integrated_full.log.gz) preserve
all ranks and validation selections. These overlapping resplits come from a
source corpus examined during earlier work; the result is exploratory. The
separate pinned RAM resplit comparison remains pending.
