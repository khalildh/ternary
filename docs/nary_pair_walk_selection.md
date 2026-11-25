# Sparse cue pairs and relation walks in one Tern memory

The [cue-pair model](nary_higher_order_counts.md) helps qualifier recovery;
the [relation walk](nary_relation_walk.md) helps principal entity roles,
especially when the exact subject–object link was absent from training. This
experiment gives one Tern memory both sparse structures. Validation chooses
one integer candidate energy per query kind and, for sufficiently represented
roles, per role. It does **not** merge ranked lists or use test labels to
choose a mode.

The first 12 modes of [the combined program](../examples/nary_pair_walk_energy.tern)
match the cue-pair model exactly. Three additional modes score a three-step
walk through relation-specific principal-entity links. The walk has no
qualifier edges in this combined program. The Tern program builds both sparse
maps from training facts, selects modes on validation ranks, and ranks all
candidate entities on test. An independent Python verifier rebuilds the
counts and graph and checks sampled filtered global ranks.

## Results

| Corpus and model | Five-fold statement-grouped validation MRR | Exploratory test MRR |
| --- | ---: | ---: |
| FB-AUTO, six count/path modes | 0.7442 | 0.7446 |
| FB-AUTO, cue pairs | 0.7911 | 0.7910 |
| FB-AUTO, principal relation walk | 0.8166 | 0.8163 |
| FB-AUTO, pair and walk selection | **0.8635** | **0.8626** |
| WikiPeople-n, cue pairs | 0.2665 | 0.2614 |
| WikiPeople-n, pair and walk selection | **0.2931** | **0.2874** |
| JF17K, cue pairs | 0.3977 | 0.4718 |
| JF17K, principal relation walk | 0.4515 | 0.5069 |
| JF17K, pair and walk selection | **0.4552** | **0.5133** |

On FB-AUTO the global validation gate chose a walk mode for subjects and
objects and a pair mode for qualifiers. Its test MRR by position was
0.7720/0.8437/0.9194. The combined model exceeds
[RAM's reported FB-AUTO 0.830 MRR](https://github.com/liuyuaa/RAM/blob/fb4de01ef1a8d26ce372e9c73b932b9928b6876b/README.md),
but FB-AUTO's test set has been examined repeatedly during this work and
RAM's tie handling differs. This is an **exploratory benchmark comparison**,
not an independent win claim. WikiPeople-n retains only statements of arity
at least three and only entity-valued target roles, so its result is not
directly comparable with RAM's full WikiPeople protocol.

### FB-AUTO protocol and tie audit

The [protocol audit](../examples/verify_ram_fbauto_protocol.py) loaded the
pinned [RAM data loader](https://github.com/liuyuaa/RAM/blob/fb4de01ef1a8d26ce372e9c73b932b9928b6876b/load_data.py)
and compared its entity IDs, every masked query, and every filtered answer
set with the Tern adapter. All **8,895 validation** and **8,564 test**
queries matched exactly. RAM's
[evaluator](https://github.com/liuyuaa/RAM/blob/fb4de01ef1a8d26ce372e9c73b932b9928b6876b/main.py)
sorts scores, so the order of equal scores can affect MRR.

The Tern program now records each selected answer's best and worst possible
rank within its tied score group. A rerun matched every one of the earlier
15 mode ranks and selected modes. On FB-AUTO, selected-score MRR is
**0.8743** under the best tie order, **0.8626** at average rank, and
**0.8590** under the worst tie order. A 2,000-resample statement bootstrap
puts worst-order MRR at **0.8485–0.8687**. Thus tie handling alone cannot
explain its numerical advantage over RAM's reported 0.830. The test-set
development history still prevents an independent benchmark claim.

![FB-AUTO tie-order bounds](../examples/fbauto_pair_walk_tiebounds.png)

The [protocol check output](../examples/fbauto_ram_protocol_audit.json),
[tie-bound summary](../examples/fbauto_pair_walk_tiebounds.json), and
[rerun ranks](../examples/fbauto_pair_walk_tiebounds_results.txt) are included.
The JF17K result remains below
[RAM's reported 0.539 MRR](https://github.com/liuyuaa/RAM/blob/fb4de01ef1a8d26ce372e9c73b932b9928b6876b/README.md)
and is also
exploratory, because its test set had been inspected in earlier experiments.
An [oracle audit](../examples/jf17k_pair_walk_oracle.json) of all 15
predefined energies found a JF17K test ceiling of **0.53889 MRR** if the true
answer were used to choose the best energy separately for every query. The
same oracle reaches 0.47898 on validation. This is not a usable model, and
its test ceiling is essentially RAM's reported 0.539. More accurate mode
selection alone cannot deliver a clear benchmark improvement; the candidate
scores need new information. Reproduce the audit with
[`analyze_nary_mode_oracle.py`](../examples/analyze_nary_mode_oracle.py).

The combined model's test gain over pair-only is 0.0716 MRR on FB-AUTO,
0.0414 on JF17K, and 0.0260 on WikiPeople-n. The statement-level paired
2,000-resample intervals are 0.0637–0.0797, 0.0397–0.0431, and
0.0229–0.0292 respectively. Its gain over principal-walk-only is 0.0463
on FB-AUTO and 0.0064 on JF17K. Five-fold statement-grouped validation
shows the same direction.

A subsequent [WD50K_33 transfer test](wd50k33_pair_walk_transfer.md)
kept the model fixed and found a smaller overall gain, concentrated in
statements absent from the earlier WD variants.
The [complete M-FB15K test](mfb15k_full_benchmark.md) found a filtered
MRR of 0.5891, below HypE's published 0.777, and a raw MRR of 0.1952.

For FB-AUTO queries whose exact target-role, counterpart, and answer link
was absent from training, the combined model reached 0.4342 subject MRR,
0.6206 object MRR, and 0.6947 qualifier MRR. The pair-only model scored
0.0526/0.2544/0.6947 on these slices. The gain reflects reusable principal
links alongside the cue-pair evidence for qualifiers. The
[cold-link analysis](../examples/fbauto_pair_walk_cold_links.json) records
counts and seen-link controls.

![FB-AUTO combined MRR](../examples/fbauto_pair_walk_energy_summary.png)
![WikiPeople-n combined MRR](../examples/wikipeople_pair_walk_energy_summary.png)
![JF17K combined MRR](../examples/jf17k_pair_walk_energy_summary.png)

The [FB-AUTO ranks](../examples/fbauto_pair_walk_energy_results.txt),
[WikiPeople-n ranks](../examples/wikipeople_pair_walk_energy_results.txt),
and [compressed JF17K ranks](../examples/jf17k_pair_walk_energy_results.txt.gz)
are committed with their summary JSON and plots.

The verifier matched 36 sampled test queries across all 15 modes on each
of FB-AUTO, JF17K, and WikiPeople-n. The first 12 test ranks in the combined logs
match the separate pair-model logs exactly. The whole Tern test loop took
30.6 seconds on FB-AUTO, 154.7 seconds on JF17K, and 26.9 seconds on
WikiPeople-n; this includes all 15 modes and is not an optimized
single-mode inference time. The extra structures contain 60,642 pair-count
entries and 5,608 unique principal links on FB-AUTO. Those counts are not
resident-memory bytes.
JF17K uses 131,256 pair entries and 101,460 principal links;
WikiPeople-n uses 188,565 and 56,750. The full Tern process also holds
training facts, filters, count maps, graph adjacency, and evaluation data.

An ablation [added qualifier links to the walk](../examples/nary_allrole_walk_energy.tern).
Compared with the principal-only walk, five-fold validation MRR moved from
0.8166 to 0.8186 on FB-AUTO and 0.4515 to 0.4552 on JF17K. Test MRR moved
from 0.8163 to 0.8166 on FB-AUTO and 0.5069 to 0.5106 on JF17K. The
FB-AUTO paired test interval includes zero; the JF17K increment is small.
On FB-AUTO's 774 qualifier queries with an unseen head–qualifier link, this
walk scored 0.4706 MRR versus 0.6947 for pair factors. The combined model
therefore keeps the cheaper principal-only walk and lets the pair feature
handle qualifiers.
On JF17K's 4,449 unseen qualifier links, the all-role walk reached 0.4689
versus 0.4222 for pair factors. Thus the qualifier walk may be useful on
that corpus, but it is not a consistent replacement for pair evidence.

## Reproduce

Prepare the pinned datasets as in the
[higher-order counts](nary_higher_order_counts.md#reproduce) and
[adaptive path report](nary_adaptive_path_energy.md#reproduce); the
[relation-walk report](nary_relation_walk.md#reproduce) gives JF17K setup.
Then run:

```sh
TERN_COMPILER=python uv run python -m tern.compiler examples/nary_pair_walk_energy.tern --run -- /tmp/tern_fbauto_nary 3388 21 3388 > examples/fbauto_pair_walk_energy_results.txt
uv run python examples/verify_nary_adaptive_path_ranks.py /tmp/tern_fbauto_nary examples/fbauto_pair_walk_energy_results.txt --pair-walk
uv run python examples/summarize_nary_adaptive_paths.py /tmp/tern_fbauto_nary examples/fbauto_pair_walk_energy_results.txt --pair-walk --baseline-log examples/fbauto_pair_path_energy_results.txt --alternate-log examples/fbauto_bipartite_walk_energy_results.txt --output examples/fbauto_pair_walk_energy_summary.json
uv run python examples/analyze_nary_walk_cold_links.py /tmp/tern_fbauto_nary examples/fbauto_pair_walk_energy_results.txt --pair-log examples/fbauto_pair_path_energy_results.txt --include-qualifier --model-name pair_walk --output examples/fbauto_pair_walk_cold_links.json
TERN_COMPILER=python uv run python -m tern.compiler examples/nary_pair_walk_energy.tern --run -- /tmp/tern_fbauto_nary 3388 21 3388 > examples/fbauto_pair_walk_tiebounds_results.txt
uv run python examples/analyze_nary_tie_bounds.py examples/fbauto_pair_walk_tiebounds_results.txt examples/fbauto_pair_walk_energy_results.txt --output examples/fbauto_pair_walk_tiebounds.json
curl -L --fail https://raw.githubusercontent.com/liuyuaa/RAM/fb4de01ef1a8d26ce372e9c73b932b9928b6876b/load_data.py -o /tmp/tern_ram_load_data.py
uv run python examples/verify_ram_fbauto_protocol.py /tmp/tern_ram_load_data.py /tmp/tern_fbauto_source /tmp/tern_fbauto_nary --output examples/fbauto_ram_protocol_audit.json
TERN_COMPILER=python uv run python -m tern.compiler examples/nary_pair_walk_energy.tern --run -- /tmp/tern_wikipeople_graph_paths 32393 240 28043 > examples/wikipeople_pair_walk_energy_results.txt
uv run python examples/verify_nary_adaptive_path_ranks.py /tmp/tern_wikipeople_graph_paths examples/wikipeople_pair_walk_energy_results.txt --pair-walk
uv run python examples/summarize_nary_adaptive_paths.py /tmp/tern_wikipeople_graph_paths examples/wikipeople_pair_walk_energy_results.txt --pair-walk --baseline-log examples/wikipeople_pair_path_energy_results.txt --output examples/wikipeople_pair_walk_energy_summary.json
uv run python examples/analyze_nary_walk_cold_links.py /tmp/tern_wikipeople_graph_paths examples/wikipeople_pair_walk_energy_results.txt --pair-log examples/wikipeople_pair_path_energy_results.txt --include-qualifier --model-name pair_walk --output examples/wikipeople_pair_walk_cold_links.json
TERN_COMPILER=python uv run python -m tern.compiler examples/nary_pair_walk_energy.tern --run -- /tmp/tern_jf17k_nary 28645 823 28645 > examples/jf17k_pair_walk_energy_results.txt
gzip -n -9 examples/jf17k_pair_walk_energy_results.txt
uv run python examples/verify_nary_adaptive_path_ranks.py /tmp/tern_jf17k_nary examples/jf17k_pair_walk_energy_results.txt.gz --pair-walk
uv run python examples/summarize_nary_adaptive_paths.py /tmp/tern_jf17k_nary examples/jf17k_pair_walk_energy_results.txt.gz --pair-walk --baseline-log examples/jf17k_pair_path_energy_results.txt.gz --alternate-log examples/jf17k_bipartite_walk_energy_results.txt.gz --output examples/jf17k_pair_walk_energy_summary.json
uv run python examples/analyze_nary_walk_cold_links.py /tmp/tern_jf17k_nary examples/jf17k_pair_walk_energy_results.txt.gz --pair-log examples/jf17k_pair_path_energy_results.txt.gz --include-qualifier --model-name pair_walk --output examples/jf17k_pair_walk_cold_links.json
TERN_COMPILER=python uv run python -m tern.compiler examples/nary_allrole_walk_energy.tern --run -- /tmp/tern_fbauto_nary 3388 21 3388 > examples/fbauto_allrole_walk_energy_results.txt
uv run python examples/verify_nary_adaptive_path_ranks.py /tmp/tern_fbauto_nary examples/fbauto_allrole_walk_energy_results.txt --walk --all-role-walk
uv run python examples/summarize_nary_adaptive_paths.py /tmp/tern_fbauto_nary examples/fbauto_allrole_walk_energy_results.txt --walk --baseline-log examples/fbauto_bipartite_walk_energy_results.txt --output examples/fbauto_allrole_walk_energy_summary.json
uv run python examples/analyze_nary_walk_cold_links.py /tmp/tern_fbauto_nary examples/fbauto_allrole_walk_energy_results.txt --pair-log examples/fbauto_pair_path_energy_results.txt --include-qualifier --output examples/fbauto_allrole_walk_cold_links.json
TERN_COMPILER=python uv run python -m tern.compiler examples/nary_allrole_walk_energy.tern --run -- /tmp/tern_jf17k_nary 28645 823 28645 > examples/jf17k_allrole_walk_energy_results.txt
gzip -n -9 examples/jf17k_allrole_walk_energy_results.txt
uv run python examples/verify_nary_adaptive_path_ranks.py /tmp/tern_jf17k_nary examples/jf17k_allrole_walk_energy_results.txt.gz --walk --all-role-walk
uv run python examples/summarize_nary_adaptive_paths.py /tmp/tern_jf17k_nary examples/jf17k_allrole_walk_energy_results.txt.gz --walk --baseline-log examples/jf17k_bipartite_walk_energy_results.txt.gz --output examples/jf17k_allrole_walk_energy_summary.json
uv run python examples/analyze_nary_walk_cold_links.py /tmp/tern_jf17k_nary examples/jf17k_allrole_walk_energy_results.txt.gz --pair-log examples/jf17k_pair_path_energy_results.txt.gz --include-qualifier --output examples/jf17k_allrole_walk_cold_links.json
```
