# Three-link rule learning on FB-AUTO binary links

The [pre-test plan](fbauto_three_edge_rule_plan.md) introduced sparse
three-link path-type rules for unseen principal-entity links. The first
implementation accidentally decoded a packed `(role, endpoint)` edge with
Tern's **rounded** integer division. Endpoints in the upper half of the ID
range therefore shifted the apparent relation label. An
[independent replay](../examples/verify_fbauto_three_edge_rule.py) found the
error while checking ranks. It reproduces all sampled original ranks when it
uses the same rounded labels. That result is an unintended value-binned
feature, not a valid typed-relation rule result.

The [corrected Tern source](../examples/fbauto_three_edge_rule_corrected.tern)
subtracts the endpoint remainder before division. It was committed at
`c6d9f299` before this corrected program's test run, but **after** the
original program's test results had been inspected. The corrected comparison
is therefore exploratory. All figures below use the corrected relation
labels and the same 1,528 binary test queries per resplit.

| Resplit | Frozen `w2` MRR | Corrected learned rule MRR | Difference | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| 903101 | 0.5413 | 0.5461 | +0.0048 | −0.0037 to +0.0136 |
| 903102 | 0.5139 | 0.5385 | +0.0246 | +0.0153 to +0.0341 |
| 903103 | 0.5361 | 0.5569 | +0.0209 | +0.0126 to +0.0296 |

The fixed rule energy exceeds the frozen `w2` energy on each resplit, meeting
the plan's numerical check. The first split's paired interval includes zero.
These are three overlapping resplits of the **same** FB-AUTO source, not
three independent corpora. The gain is confined to binary queries; it has
not been added to or measured in the complete variable-arity memory.

Two ablations test whether the gain comes from learning the path weights:

| Resplit | Learned rules | Exclude direct-link paths from rule support | Unweighted three-link counts |
| --- | ---: | ---: | ---: |
| 903101 | 0.5461 | 0.5462 | 0.4960 |
| 903102 | 0.5385 | 0.5384 | 0.4925 |
| 903103 | 0.5569 | 0.5559 | 0.4998 |

The support-exclusion ablation removes a path from a training rule's support
count if it traverses the direct endpoint pair whose role it is meant to
predict. Its near-identical result argues that the rule score is not solely
learning direct-link reuse. Replacing learned weights with unit counts loses
0.0501, 0.0459, and 0.0571 MRR respectively; 2,000 paired statement
bootstrap intervals for these differences are wholly positive on all three
splits. Thus the **learned path-type weights** contribute real predictive
signal in this local test.

The corrected programs retain roughly 5,600 directed, labelled graph edges.
They enumerate 0.80–0.84 million three-edge training paths and learn 46,
118, and 94 nonzero rule-support entries across the resplits. These are
structure counts, **not measured resident-memory bytes**. Each query still
walks local graph branches and ranks all 3,388 entities; this experiment
does not establish context-length-independent query cost or arbitrary-role
scaling. An exact observed-link set is retained for the score. It must not
be confused with inferred links.

A native Tern run over all 1,562 validation and 1,528 test binary queries on
resplit 903101 took **2.20 seconds** and reached **48,037,888 bytes maximum
resident set size** (about 45.8 MiB), measured by macOS `/usr/bin/time -l`.
That includes graph and rule construction, input parsing, and both splits;
it is not an isolated per-query timing or serialized-model byte count.

The [corrected rank summary](../examples/fbauto_three_edge_rule_corrected_summary.json),
[ablation summary](../examples/fbauto_three_edge_ablations.json),
[72 sampled independent full-rank replays](../examples/fbauto_three_edge_rule_corrected_verify.json),
[summarizer](../examples/summarize_fbauto_three_edge_rule.py), and
[compressed logs](../examples/fbauto_resplit_903101_three_edge_rule_corrected_full.log.gz)
preserve the evidence. The original unintended-encoding logs and summary
are retained for audit. The matched RAM comparison is still a separate
pending experiment.

![Matched binary MRR on the three FB-AUTO resplits](../examples/fbauto_three_edge_ablations.png)
