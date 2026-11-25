# Relation-aware sparse walk for n-ary memory

The [two-cue count model](nary_higher_order_counts.md) helped FB-AUTO but wrote
one count for every observed pair of cues and target. This experiment tests a
different source of reusable evidence: subject–object links within each
relation. It uses the same RAM masked-entity protocol, integer Tern learning
and ranking, and validation-only mode selection.

## Memory and query

For each training statement, the Tern program stores directed subject/object
neighbors keyed by the target role and the entity in the other principal
position. Duplicate edges are removed. To answer a subject or object query,
it follows three alternating steps within that role's bipartite graph:

`cue entity → possible targets → other cue entities → possible targets`.

A high-degree intermediate node contributes less; nodes with degree above 128
are skipped to bound work. Each candidate receives an integer walk score. The
program tests three fixed energies: the previous full count score plus one or
two walk buckets, or the other-cue count score plus one walk bucket. The first
six modes match the earlier count/path program exactly. Qualifier roles have
no principal-position walk and use the earlier sparse counts. Validation
selects one mode per kind and, with at least 10 validation queries, per role.
No test labels train the memory or select modes. All candidates, including
entities outside the sparse active set, count toward filtered ranks; absent
candidates receive zero score. The walk proposes candidates rather than
certifying an observed association.

This is a specialized reusable component inside the n-ary query system. The
walk uses the two principal entity positions of each fact; the remaining
positions still enter through the earlier sparse cue counts. It does not yet
learn an arbitrary higher-order rule over all positions.

A later [combined experiment](nary_pair_walk_selection.md) gives one Tern
memory both this walk and the cue-pair factors, with validation choosing a
single energy per role.

## Results

| FB-AUTO model | Extra sparse entries | Five-fold validation MRR | Exploratory test MRR |
| --- | ---: | ---: | ---: |
| Previous six-mode count/path | 0 | 0.7442 | 0.7446 |
| Two-cue factors | 60,642 | 0.7911 | 0.7910 |
| Relation-aware three-step walk | 5,608 edges | **0.8166** | **0.8163** |

The Tern FB-AUTO test loop took 16.6 seconds with the walk, compared with
27.5 seconds for the pair model. An observed process RSS during the walk run
was about 64 MB; the pair run's measured peak was 84.8 MB. These are whole
process measurements, not packed memory payloads.

The walk adds 0.0716 test MRR over the matched six-mode run, with a
statement-level paired bootstrap interval of 0.0637–0.0797 (2,000 resamples).
Its subject/object test MRR is 0.7692/0.8395. This FB-AUTO test is
**exploratory**: previous experiments inspected the same test set. The result
remains below [RAM's published FB-AUTO 0.830 MRR](https://github.com/liuyuaa/RAM/blob/fb4de01ef1a8d26ce372e9c73b932b9928b6876b/README.md),
and the ranking tie rule differs.

The [unseen-link analysis](../examples/fbauto_bipartite_walk_cold_links.json)
excludes queries whose exact target-role, counterpart-entity, and answer-entity
link appeared in training. Each principal role has 820 such queries. On
subjects, MRR rises from 0.0526 for the six-mode control and pair model to
0.4342 for the walk; on objects it rises from 0.2499/0.2544 to 0.6162.
This isolates a reusable relation pattern from exact-link recall.

![FB-AUTO relation-walk MRR](../examples/fbauto_bipartite_walk_energy_summary.png)

The [FB-AUTO Tern ranks](../examples/fbauto_bipartite_walk_energy_results.txt)
and [summary JSON](../examples/fbauto_bipartite_walk_energy_summary.json) are
included in the repository.

The [independent rank verifier](../examples/verify_nary_adaptive_path_ranks.py)
matched 36 sampled filtered all-entity FB-AUTO ranks in all nine modes. It
rebuilds the edge graph and scores from source facts rather than reading the
Tern memory. The summary program also checked that the first six test ranks
exactly match the prior six-mode log.

## JF17K transfer

The same fixed walk feature was tested on RAM's pinned JF17K split
(61,104 train, 15,275 validation, and 24,568 test statements; arity 2–6).
Its 823 relation-position roles and 28,645 entity candidates make the test
substantially wider than FB-AUTO. The split is adapted by
[the dataset adapter](../examples/prepare_fbauto_nary.py) into one masked
query for every entity position, with filtered answers from all three splits.
There are no identical complete statements shared across these three files.
The [original JF17K release](https://site.uottawa.ca/~yymao/JF17K/) warns
about redundancy; that caveat does not disappear merely because the pinned
split has no identical full lines across files.

| JF17K model | Extra sparse entries | Five-fold validation MRR | Exploratory test MRR |
| --- | ---: | ---: | ---: |
| Previous six-mode count/path | 0 | 0.3939 | 0.4652 |
| Two-cue factors | 131,256 | 0.3977 | 0.4718 |
| Relation-aware three-step walk | 101,460 edges | **0.4515** | **0.5069** |

The JF17K Tern test loop took 95.4 seconds with the walk versus 197.9
seconds with pair factors. The observed walk process RSS was about 527 MB;
the pair process was about 544 MB during its run. These figures include
source facts, filters, graphs, and runtime state.

The walk adds 0.0417 test MRR over the six-mode control reconstructed from
the same Tern ranks, with a statement-level bootstrap interval of
0.0400–0.0433. Its subject/object/qualifier test MRR is
0.5344/0.4299/0.5727. The qualifier value arises from validation selection
among the unchanged six base modes; the walk has no qualifier graph. The
independent verifier matched 36 sampled filtered all-entity JF17K ranks
across all nine modes.

The [JF17K unseen-link analysis](../examples/jf17k_bipartite_walk_cold_links.json)
has 14,205 queries per principal role. Subject MRR rises from 0.2228 for
the six-mode control and 0.2245 for the pair model to 0.3263 for the walk.
Object MRR rises from 0.2500/0.2507 to 0.3389. These gains occur where the
exact subject–object link is absent from training.

The result is below [RAM's published JF17K 0.539 MRR](https://github.com/liuyuaa/RAM/blob/fb4de01ef1a8d26ce372e9c73b932b9928b6876b/README.md).
RAM's [evaluation code](https://github.com/liuyuaa/RAM/blob/fb4de01ef1a8d26ce372e9c73b932b9928b6876b/main.py)
ranks filtered entities by sorting model outputs; this experiment gives
equal-scoring candidates their average rank. The JF17K test is also
exploratory because the preceding pair-model test was inspected before this
run. These numbers support transfer of the walk feature, not a benchmark win.

![JF17K relation-walk MRR](../examples/jf17k_bipartite_walk_energy_summary.png)

The [JF17K compressed Tern ranks](../examples/jf17k_bipartite_walk_energy_results.txt.gz),
[pair-model ranks](../examples/jf17k_pair_path_energy_results.txt.gz), and
[summary JSON](../examples/jf17k_bipartite_walk_energy_summary.json) are
included in the repository.

## Reproduce

Prepare the pinned RAM split as in the
[FB-AUTO report](fbauto_frozen_nary_paths.md#reproduce), then run:

```sh
TERN_COMPILER=python uv run python -m tern.compiler examples/nary_bipartite_walk_energy.tern --run -- /tmp/tern_fbauto_nary 3388 21 3388 > examples/fbauto_bipartite_walk_energy_results.txt
uv run python examples/verify_nary_adaptive_path_ranks.py /tmp/tern_fbauto_nary examples/fbauto_bipartite_walk_energy_results.txt --walk
uv run python examples/summarize_nary_adaptive_paths.py /tmp/tern_fbauto_nary examples/fbauto_bipartite_walk_energy_results.txt --walk --baseline-log examples/fbauto_adaptive_path_energy_results.txt --output examples/fbauto_bipartite_walk_energy_summary.json
uv run python examples/analyze_nary_walk_cold_links.py /tmp/tern_fbauto_nary examples/fbauto_bipartite_walk_energy_results.txt --pair-log examples/fbauto_pair_path_energy_results.txt --output examples/fbauto_bipartite_walk_cold_links.json
git clone https://github.com/liuyuaa/RAM.git /tmp/tern_ram_benchmark
git -C /tmp/tern_ram_benchmark checkout fb4de01ef1a8d26ce372e9c73b932b9928b6876b
cp -R /tmp/tern_ram_benchmark/data/JF17K /tmp/tern_jf17k_source
uv run python examples/prepare_fbauto_nary.py /tmp/tern_jf17k_source /tmp/tern_jf17k_nary --dataset-name JF17K
TERN_COMPILER=python uv run python -m tern.compiler examples/nary_pair_path_energy.tern --run -- /tmp/tern_jf17k_nary 28645 823 28645 > examples/jf17k_pair_path_energy_results.txt
gzip -n -9 examples/jf17k_pair_path_energy_results.txt
uv run python examples/summarize_nary_adaptive_paths.py /tmp/tern_jf17k_nary examples/jf17k_pair_path_energy_results.txt.gz --pair --output examples/jf17k_pair_path_energy_summary.json
TERN_COMPILER=python uv run python -m tern.compiler examples/nary_bipartite_walk_energy.tern --run -- /tmp/tern_jf17k_nary 28645 823 28645 > examples/jf17k_bipartite_walk_energy_results.txt
gzip -n -9 examples/jf17k_bipartite_walk_energy_results.txt
uv run python examples/verify_nary_adaptive_path_ranks.py /tmp/tern_jf17k_nary examples/jf17k_bipartite_walk_energy_results.txt.gz --walk
uv run python examples/summarize_nary_adaptive_paths.py /tmp/tern_jf17k_nary examples/jf17k_bipartite_walk_energy_results.txt.gz --walk --output examples/jf17k_bipartite_walk_energy_summary.json
uv run python examples/analyze_nary_walk_cold_links.py /tmp/tern_jf17k_nary examples/jf17k_bipartite_walk_energy_results.txt.gz --pair-log examples/jf17k_pair_path_energy_results.txt.gz --output examples/jf17k_bipartite_walk_cold_links.json
```
