# WD50K_100: mask every entity role

Follow-up: [sparse hyperedge paths for subject/object prediction](wd50k100_graph_paths.md).
The later [adaptive path-energy experiment](nary_adaptive_path_energy.md)
also evaluates qualifier targets across three datasets.

The earlier [WD50K_100 probe](wd50k100_factorized_counts.md) predicted only
the main object. This follow-up masks **each subject, object, and qualifier
value** in turn, then predicts it from the other role/value pairs. It tests
the variable-arity Tern memory closer to its intended use. The result is
useful but remains well below published head/object systems.

## Method

The pinned [StarE WD50K_100 statements](https://github.com/migalkin/StarE/tree/master/data/clean/wd50k_100/statements)
contain 22,738 train, 3,279 validation, and 5,297 test statements. The
updated [adapter](../examples/prepare_wd50k100_nary.py) emits one query for
every entity position: **78,345 train, 11,317 validation, and 18,438 test**
masked-role examples. Qualifier roles remain distinct; a qualifier target
receives the subject, object, and all other qualifier pairs as cues. The
adapted test arity ranges from 3 to 23, with no fixed padding. The source
archive, split, commit, and hashes are unchanged from the tail-only probe.

The same [Tern sparse factor model](../examples/wikipeople_nary_factorized_counts.tern)
learns 170,746 cue–target count entries and 26,528 target-role/value
frequency entries from **training statements only**. Its score is
`8×head-cue count bucket + 2×sum(other-cue count buckets) + target frequency bucket`.
For a subject target, the main object is the first cue. For an object or
qualifier target, the main subject is first. Scores are integer-only. The
controls use the first cue plus frequency or the remaining cues plus
frequency. The model can use a variable number of cues, but these learned
factors are **pairwise** cue–target statistics; they do not model an
interaction among several cues.

Each query ranks all 18,791 entity IDs observed in the source statement
files. Other known correct values for its exact partial fact are filtered
across train, validation, and test. Exact score ties receive average rank.
An independent [verifier](../examples/verify_wikipeople_global_ranks.py)
matched 50 sampled all-entity test ranks in each Tern scoring mode.

The program also chooses **one** scorer per target kind using validation
reciprocal-rank sums. Validation chose remaining-cues-only for subjects and
factorized for objects and qualifiers. It makes no choice using test labels,
and it never averages or fuses candidate rankings.

## Results

![WD50K_100 masked-role results](../examples/wd50k100_all_roles_factorized_summary.png)

| Test target | Queries | First cue only MRR | Factorized MRR | Other cues only MRR | Validation gate MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| Subject | 5,297 | 0.050 | 0.102 | **0.225** | **0.225** |
| Object | 5,297 | 0.091 | 0.130 | **0.190** | 0.130 |
| Qualifier value | 7,844 | 0.263 | **0.373** | 0.262 | **0.373** |
| **All positions** | **18,438** | 0.152 | 0.225 | 0.231 | **0.260** |

Across all positions, the gate reached **17.8% Hits@1** and **41.4%
Hits@10**. Its MRR gain over other-cues-only was **0.0298**; a paired
2,000-resample query-level bootstrap gave a 95% interval of **0.0258–0.0337**.
Several masked queries come from the same statement, so this interval does
not represent independent-statement uncertainty.
The factorized scorer was especially useful for qualifier targets, gaining
0.110 MRR over first-cue-only. The validation gate made the wrong choice
for object targets: factorized beat other-cues-only on validation (0.202
versus 0.175 MRR), but lost on test (0.130 versus 0.190). This is a
specific generalization failure, not a noise-level claim.

The [StarE paper](https://aclanthology.org/2020.emnlp-main.596.pdf) reports
**0.654 MRR** on WD50K_100 for its head/object link-prediction setup. Our
combined all-position score uses a different target mix and should not be
compared directly to that number. Even considering just our subject and
object rows, the gap is large. This experiment does **not** beat a
published benchmark. It establishes that variable-arity sparse cue–target
factors recover useful qualifier values, while the fixed head/other-cue
balance is inadequate for main-triple prediction.

The count entries alone would occupy about **2.05 MB of packed 64-bit
key/32-bit count payload**; this excludes dictionaries, maps, role domains,
entity IDs, filtering records, and runtime overhead. The saved Tern Python
backend timed the three scorers, rank calculations, and gate at about
**0.50 ms per test query**. This is not measured resident memory or a
single-score native inference benchmark.

## Reproduce

Use the pinned source files from the [tail-only report](wd50k100_factorized_counts.md#reproduce)
and run from the repository root:

```sh
uv run python examples/prepare_wd50k100_nary.py /tmp/tern_wd50k100_source /tmp/tern_wd50k100_all_roles --all-roles
TERN_COMPILER=python uv run python -m tern.compiler examples/wikipeople_nary_factorized_counts.tern --run -- /tmp/tern_wd50k100_all_roles 18791 542 kind_gate > examples/wd50k100_all_roles_factorized_results.txt
uv run python examples/verify_wikipeople_global_ranks.py /tmp/tern_wd50k100_all_roles examples/wd50k100_all_roles_factorized_results.txt
uv run python examples/summarize_wd50k100_all_roles.py examples/wd50k100_all_roles_factorized_results.txt /tmp/tern_wd50k100_all_roles --output examples/wd50k100_all_roles_factorized_summary.json
```

The [raw Tern ranks](../examples/wd50k100_all_roles_factorized_results.txt),
[summary JSON](../examples/wd50k100_all_roles_factorized_summary.json), and
[plot](../examples/wd50k100_all_roles_factorized_summary.png) are committed.
