# WD50K_100: sparse hyperedge paths for entity prediction

Follow-up: [typed paths and a validation relation gate](wd50k100_typed_paths.md).

The [all-role count model](wd50k100_all_roles.md) predicts qualifier values
reasonably but is weak on held-out subjects and objects. This follow-up tests
whether paths through **training statements** help it rank unseen main pairs.
It uses the same pinned WD50K_100 split and 5,297 test statements.

## Method

The [Tern program](../examples/wd50k100_graph_paths.tern) builds an
undirected entity graph from each training statement. Every subject, object,
and qualifier value in a statement is connected to every other value in that
statement; duplicate edges are kept once. This is a sparse clique expansion
of the observed hyperedge, not storage of validation or test statements. It
contains **66,666 edges** over **17,684 nodes**. Relation roles identify the
count features but are not graph vertices.

For a masked subject or object, the opposite main entity is the starting
vertex. A candidate receives the sum of `1024/(degree(middle)+1)` over its
two-hop paths through each middle vertex. The path sum is placed in a capped
integer log bucket and added to one of two existing count scores. The program
tests path weights 0, 1, 2, and 4 for each count score. Validation selects
one scoring mode separately for subject and object. It selected **other-cue
counts + path weight 1** for both. It never combines candidate rankings.

The evaluation ranks every one of the 18,791 entity IDs, filters other known
correct answers for the exact masked query, and gives exact score ties their
average rank. All training and ranking are in Tern with integer arithmetic.
The Python adapter only prepares data and filters; the summary script checks
that the no-path Tern ranks exactly match the earlier all-role control on all
10,594 subject/object test queries. The source split, IDs, and filters are
identical to that control.

## Results

![WD50K_100 graph path results](../examples/wd50k100_graph_paths_summary.png)

| Test target | Queries | Factor count MRR | Other-cue count MRR | Selected graph-path MRR | Graph Hits@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Subject | 5,297 | 0.102 | 0.225 | **0.235** | 38.6% |
| Object | 5,297 | 0.130 | 0.190 | **0.236** | 46.5% |
| Both | 10,594 | 0.116 | 0.207 | **0.236** | 42.6% |

The gain over other-cue counts is **0.0284 MRR** across both query kinds. A
2,000-resample paired bootstrap, resampling whole statements so their subject
and object queries stay together, gives a 95% interval of **0.0231–0.0338**.
The object gain is larger than the subject gain. Subject Hits@1 actually
falls from 15.5% to 15.1%, even though its MRR and Hits@10 rise.

This graph helps rank entities but does not learn a higher-order relation
rule or recover every valid answer. It uses untyped paths and may reward
entity popularity. The result is still far below the published StarE
WD50K_100 head/object MRR of 0.654, with protocol details that may differ;
it is **not a benchmark win**. A next test should learn relation- or
qualifier-typed path features, without using validation or test statements
to construct paths.

The graph's packed payload is about **1.07 MB** if each undirected edge is
stored as two 32-bit neighbor IDs plus one 64-bit deduplication key. This is
an illustrative payload, excluding hash-map allocation, list capacity,
count tables, role domains, source data, and filters. The count table has
170,746 entries, with about 2.05 MB of packed 64-bit key/32-bit count
payload. The Python-backed Tern program took **22.1 seconds** for the test
loop, about **2.09 ms per evaluated subject/object query** including the
pass over qualifier queries. This is not optimized native inference timing.

## Reproduce

Prepare the pinned source files as in the [all-role report](wd50k100_all_roles.md#reproduce),
then run from the repository root:

```sh
uv run python examples/prepare_wd50k100_nary.py /tmp/tern_wd50k100_source /tmp/tern_wd50k100_all_roles --all-roles
TERN_COMPILER=python uv run python -m tern.compiler examples/wd50k100_graph_paths.tern --run -- /tmp/tern_wd50k100_all_roles 18791 542 > examples/wd50k100_graph_paths_results.txt
uv run python examples/summarize_wd50k100_graph_paths.py examples/wd50k100_graph_paths_results.txt examples/wd50k100_all_roles_factorized_results.txt --output examples/wd50k100_graph_paths_summary.json
```

The [raw ranks](../examples/wd50k100_graph_paths_results.txt),
[summary JSON](../examples/wd50k100_graph_paths_summary.json), and
[plot](../examples/wd50k100_graph_paths_summary.png) are committed.
