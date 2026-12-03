# WD50K_100: typed paths and a relation gate

Follow-up: [adaptive candidate energies across three n-ary datasets](nary_adaptive_path_energy.md).

The [untyped two-hop graph](wd50k100_graph_paths.md) improved entity ranking.
This experiment asks whether paths that retain the **roles** entities played
in training statements add useful information. Training and scoring remain
integer-only in Tern, with the same WD50K_100 split and all-entity filtered
rank protocol.

## Method

The [typed graph](../examples/wd50k100_typed_paths.tern) represents a node
as `(role, entity)`. A training statement connects all its role/entity pairs.
This produces 85,373 distinct typed edges among 26,528 nodes, alongside the
earlier 66,666 untyped edges. A masked subject or object starts at its known
opposite main role/entity, traverses two typed edges, and only scores endpoints
having the target role. As before, intermediate degree downweights each path
and the integer path sum is log-bucketed.

Positive typed-path weights of 1, 2, and 4 all made validation ranking worse.
The [signed-path program](../examples/wd50k100_signed_typed_paths.tern) then
tested weights of −1, −2, and −4, both with and without the validated untyped
path. The global validation choice still retained **untyped path only** for
both target kinds. This matters: the signed path must not be called a
validation-selected global improvement.

The signed effect varied by relation. The Tern program therefore also fits a
simple validation-only gate for each target role: use `untyped path − typed
path` when that role has at least 10 validation queries and the summed
reciprocal-rank gain is positive; otherwise use the untyped score. It selected
22 of 196 target roles. This is a scoring rule learned from validation labels,
not a relation rule learned only from the training statements.

## Results

![WD50K_100 relation-gated paths](../examples/wd50k100_signed_typed_paths_summary.png)

| Test target | Queries | Untyped MRR | Relation-gated MRR | Gated Hits@10 |
| --- | ---: | ---: | ---: | ---: |
| Subject | 5,297 | 0.235 | **0.254** | 41.7% |
| Object | 5,297 | 0.236 | **0.253** | 49.6% |
| Both | 10,594 | 0.236 | **0.254** | 45.6% |

The test gain over untyped paths is 0.0180 MRR. A paired 2,000-resample
statement bootstrap gives an interval of 0.0164–0.0197. Within validation,
five-fold statement-grouped cross-fitting of the same gate improves MRR from
0.2454 to 0.2622 over 6,558 subject/object queries. The cross-fit calculation
uses frozen Tern rank outputs; the final relation gate runs in Tern.

**This is exploratory, not a clean held-out benchmark result.** The signed
feature and gate were developed after inspecting WD50K_100 test behavior.
In fact, applying the signed penalty globally raises test MRR to 0.2744 but
*lowers* validation MRR, a warning about split sensitivity. The reported
test interval describes sampling variation of this already-developed rule;
it does not undo the test-set feedback. An untouched dataset or fresh split
is needed to confirm the gate. The result remains far below published
WD50K_100 head/object performance.

The raw no-path and untyped-path ranks match the preceding Tern run on every
subject/object test query. The typed graph's illustrative packed payload is
about 2.05 MB for two 64-bit endpoint codes and one 64-bit deduplication key
per edge. That excludes map/list overhead and is in addition to the untyped
graph and count tables. The signed Tern test loop took about 22.6 seconds;
this is Python-backed execution, not optimized native inference.

A later independent rank audit found and corrected an edge case for negative
signed scores: zero-scored entities outside the sparse candidate set must
rank above a negative-scored true target. The corrected Tern run preserved
the reported validation gate, selected test MRR, and cross-fit MRR; some
rejected signed-mode ranks changed. The committed ranks and summary are from
the corrected run.

## Reproduce

Use the [pinned dataset preparation](wd50k100_all_roles.md#reproduce), then:

```sh
TERN_COMPILER=python uv run python -m tern.compiler examples/wd50k100_typed_paths.tern --run -- /tmp/tern_wd50k100_all_roles 18791 542 > examples/wd50k100_typed_paths_results.txt
TERN_COMPILER=python uv run python -m tern.compiler examples/wd50k100_signed_typed_paths.tern --run -- /tmp/tern_wd50k100_all_roles 18791 542 > examples/wd50k100_signed_typed_paths_results.txt
uv run python examples/summarize_wd50k100_signed_paths.py examples/wd50k100_signed_typed_paths_results.txt examples/wd50k100_graph_paths_results.txt --output examples/wd50k100_signed_typed_paths_summary.json
```

The [positive-weight ranks](../examples/wd50k100_typed_paths_results.txt),
[signed-weight ranks](../examples/wd50k100_signed_typed_paths_results.txt),
and [summary JSON](../examples/wd50k100_signed_typed_paths_summary.json)
are committed.
