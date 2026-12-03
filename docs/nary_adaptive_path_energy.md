# Adaptive sparse path energy across n-ary datasets

Untouched-source follow-up: [frozen FB-AUTO evaluation](fbauto_frozen_nary_paths.md).
Higher-order follow-up: [sparse two- and three-cue factors](nary_higher_order_counts.md).

The earlier sparse count memory and two-hop graph paths each helped on some
masked roles and hurt on others. This experiment keeps both as **candidate
energies** and lets validation choose one scoring mode per target role. The
same [Tern program](../examples/nary_adaptive_path_energy.tern) runs on
WD50K_100, WD50K_66, and WikiPeople-n. It ranks every entity for masked
subjects, objects, and entity-valued qualifier positions.

## Model and protocol

The training split supplies sparse `(target role, cue role/value, target
entity)` counts, target frequencies, an untyped entity graph, and a typed
`(role, entity)` graph. Each training statement contributes one clique to
each graph. A query can contain any number of supplied role/value cues. Its
first cue is the opposite main entity for subject/object prediction, or the
main subject for qualifier prediction. The Tern program computes six integer
energies for every active candidate:

| Mode | Energy |
| --- | --- |
| `f0` | `8×first-cue bucket + 2×other-cue buckets + prior bucket` |
| `f1` | `f0 + untyped two-hop path bucket` |
| `f1tn` | `f1 − typed two-hop path bucket` |
| `q0` | `2×other-cue buckets + prior bucket` |
| `q1` | `q0 + untyped two-hop path bucket` |
| `q1tn` | `q1 − typed two-hop path bucket` |

Path contributions are `1024/(degree(middle)+1)`, using Tern's nearest
integer division. A log bucket caps their scale. Counts, paths, scoring,
validation selection, and global ranking run in Tern; no float model
training or fusion of candidate rankings is involved.

For each target kind, validation first picks one global mode. For a target
role with at least 10 validation queries, its own validation reciprocal-rank
sum picks a mode; rarer roles use the global mode. All six modes use the
same training facts and filtered candidate set. This **learns a discrete
decoder choice**, while the underlying count and path features remain fixed.
It does not learn general higher-order factors from arbitrary role sets.

The WD50K_100 [adapter](../examples/prepare_wd50k100_nary.py) now accepts
binary statements as well, without changing its original WD50K_100 output.
The [WikiPeople adapter](../examples/prepare_wikipeople_graph_paths.py) keeps
literal dates as cues but only entity IDs as graph vertices and ranked
answers. WD50K_66 is a different arity mix from the same StarE source;
many statements overlap WD50K_100. WikiPeople is a separate corpus. All
source commits and SHA-256 hashes are recorded in the generated manifests.

Before adding the adaptive selector, I ran the frozen WD50K signed-path
gate on WD50K_66 and WikiPeople. It raised WD50K_66 subject/object MRR
from 0.178 to 0.190 versus its untyped-path score, but on WikiPeople the
same gate barely changed 0.1308 to 0.1309. The
[WD50K_66 ranks](../examples/wd50k66_signed_typed_paths_results.txt) and
[WikiPeople code](../examples/wikipeople_signed_typed_paths.tern) with
[ranks](../examples/wikipeople_signed_typed_paths_results.txt) preserve that
negative transfer check. This motivated choosing among whole energies from
validation rather than assuming the WD50K cue balance transfers.

Every test rank considers all source entity IDs: 18,791 for WD50K_100,
27,346 for WD50K_66, and 28,043 for WikiPeople-n. Other correct answers
for the exact partial fact are filtered across source splits, and exact
score ties receive average rank. The [independent verifier](../examples/verify_nary_adaptive_path_ranks.py)
recomputed 37 sampled full-entity test ranks in **each** corpus across all
six modes, including a true candidate with negative signed energy. For
WikiPeople object targets, all 4,264 `f0` and `q0` ranks exactly match the
earlier fixed-factor Tern run. The changed WD50K adapter regenerated
byte-identical WD50K_100 training/test facts and manifest.

## Results

| Corpus | Test target | Queries | Fixed factor `f0` MRR | Global validation MRR | Per-role validation MRR |
| --- | --- | ---: | ---: | ---: | ---: |
| WD50K_100 | Subject | 5,297 | 0.102 | 0.235 | **0.260** |
| WD50K_100 | Object | 5,297 | 0.130 | 0.213 | **0.239** |
| WD50K_100 | Qualifier | 7,844 | 0.373 | 0.408 | **0.423** |
| WD50K_66 | Subject | 8,045 | 0.074 | 0.166 | **0.182** |
| WD50K_66 | Object | 8,045 | 0.166 | 0.166 | **0.237** |
| WD50K_66 | Qualifier | 8,113 | 0.374 | 0.407 | **0.419** |
| WikiPeople-n | Subject | 4,264 | 0.098 | 0.104 | **0.114** |
| WikiPeople-n | Object | 4,264 | 0.297 | 0.303 | **0.315** |
| WikiPeople-n | Qualifier | 1,119 | 0.587 | 0.595 | **0.609** |

![WD50K_100 results](../examples/wd50k100_adaptive_path_energy_summary.png)
![WD50K_66 results](../examples/wd50k66_adaptive_path_energy_summary.png)
![WikiPeople-n results](../examples/wikipeople_adaptive_path_energy_summary.png)

The role selector also improves **five-fold statement-grouped validation
cross-fitting**, which chooses its modes on four folds and evaluates on the
fifth:

| Corpus | Fixed factor MRR | Global gate MRR | Per-role gate MRR |
| --- | ---: | ---: | ---: |
| WD50K_100 | 0.275 | 0.315 | **0.334** |
| WD50K_66 | 0.227 | 0.254 | **0.275** |
| WikiPeople-n | 0.247 | 0.253 | **0.266** |

These are useful gains for the sparse n-ary memory, especially across
different target roles. They are **exploratory**: all three source test
splits had been examined during model development, and the score family was
expanded in response to them. WD50K_66 also shares statements with
WD50K_100. The cross-fits are out-of-fold checks of the final selector,
not a substitute for an untouched benchmark. The published benchmark
protocols differ, and this experiment does not establish a benchmark win.

The program still uses pairwise cue–target counts and two-hop graph paths;
it has no learned interaction across all supplied cues. Graph construction
is quadratic in a statement's number of values, and high-degree path
expansion can be expensive. Python-backed Tern test loops took about 35.6,
51.3, and 11.0 seconds for WD50K_100, WD50K_66, and WikiPeople respectively.
Those loops score all six modes; they are not optimized single-mode native
inference timings. Packed count and edge payloads exclude map and list
overhead, so the saved files do not establish resident memory cost.

## Reproduce

Prepare the pinned WD50K_100 files as in the [earlier report](wd50k100_all_roles.md#reproduce).
The pinned StarE commit also contains `data/clean/wd50k_66/statements`.
Prepare WikiPeople-n from the pinned source in the
[WikiPeople report](wikipeople_nary_factorized_counts.md#evaluation).
Then run from the repository root:

```sh
mkdir -p /tmp/tern_wd50k66_source
for split in train valid test; do curl -L --fail "https://raw.githubusercontent.com/migalkin/StarE/b294b9e2cde97ab9e81d2736b7f1f0959c9fd98b/data/clean/wd50k_66/statements/$split.txt" -o "/tmp/tern_wd50k66_source/$split.txt"; done
uv run python examples/prepare_wd50k100_nary.py /tmp/tern_wd50k66_source /tmp/tern_wd50k66_all_roles --all-roles --dataset-name WD50K_66/statements
uv run python examples/prepare_wikipeople_graph_paths.py /tmp/tern_wikipeople_benchmark/WikiPeople-n /tmp/tern_wikipeople_graph_paths
TERN_COMPILER=python uv run python -m tern.compiler examples/nary_adaptive_path_energy.tern --run -- /tmp/tern_wd50k100_all_roles 18791 542 18791 > examples/wd50k100_adaptive_path_energy_results.txt
TERN_COMPILER=python uv run python -m tern.compiler examples/nary_adaptive_path_energy.tern --run -- /tmp/tern_wd50k66_all_roles 27346 836 27346 > examples/wd50k66_adaptive_path_energy_results.txt
TERN_COMPILER=python uv run python -m tern.compiler examples/nary_adaptive_path_energy.tern --run -- /tmp/tern_wikipeople_graph_paths 32393 240 28043 > examples/wikipeople_adaptive_path_energy_results.txt
uv run python examples/verify_nary_adaptive_path_ranks.py /tmp/tern_wd50k100_all_roles examples/wd50k100_adaptive_path_energy_results.txt --extra-indices 669
uv run python examples/verify_nary_adaptive_path_ranks.py /tmp/tern_wd50k66_all_roles examples/wd50k66_adaptive_path_energy_results.txt --extra-indices 632
uv run python examples/verify_nary_adaptive_path_ranks.py /tmp/tern_wikipeople_graph_paths examples/wikipeople_adaptive_path_energy_results.txt --extra-indices 3447
```

Run `examples/summarize_nary_adaptive_paths.py DATA_DIR LOG --output SUMMARY.json`
for each corpus to regenerate the committed summaries and plots. The raw
Tern logs, JSON summaries, and plots are in `examples/`.
