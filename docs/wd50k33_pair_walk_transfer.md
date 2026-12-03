# Fixed pair-and-walk memory on WD50K_33

This transfer test runs the already fixed
[Tern pair-and-walk model](nary_pair_walk_selection.md) on
[StarE's WD50K_33 statement split](https://github.com/migalkin/StarE/tree/b294b9e2cde97ab9e81d2736b7f1f0959c9fd98b/data/clean/wd50k_33/statements).
The model and its 15 integer energy modes were chosen before any WD50K_33
result was inspected. The [adapter](../examples/prepare_wd50k100_nary.py)
emits one masked query per entity role and retains the original train,
validation, and test statement split. Validation chooses one mode per kind
and, with at least 10 examples, per role. The pair-only Tern program runs
on the same facts as a matched control.

The split has 73,406 training, 10,568 validation, and 18,133 test
statements, yielding 179,767/25,872/44,750 masked-role queries. It has
994 roles and 38,123 candidate values. The source files were byte-checked
against pinned StarE commit `b294b9e2cde97ab9e81d2736b7f1f0959c9fd98b`;
their SHA-256 hashes are recorded in the
[manifest](../examples/wd50k33_manifest.json).

WD50K_33 is related to the earlier WD50K_66 and WD50K_100 variants.
Exact-line comparison of all source splits shows that 8,783 of its 18,133
test statements appear somewhere in those earlier variants. The other
9,350 statements form an **exclusive transfer subset**. The
[analysis script](../examples/analyze_wd50k33_transfer.py) reports all,
shared, and exclusive results with statement-level paired bootstrap
intervals. Exclusivity here means absent from the earlier variant files;
it does not make this a separate benchmark distribution.

## Results

Five-fold statement-grouped validation MRR was 0.2063 for pair-only and
0.2128 for pair-plus-walk. The full filtered test evaluated all 38,123
candidate values for every masked role:

| Test cohort | Queries | Pair-only MRR | Pair-plus-walk MRR | Paired gain, 95% statement bootstrap |
| --- | ---: | ---: | ---: | ---: |
| All WD50K_33 statements | 44,750 | 0.2147 | **0.2178** | +0.0031 [0.0020, 0.0042] |
| Exclusive of earlier WD variants | 19,049 | 0.1380 | **0.1479** | +0.0099 [0.0081, 0.0116] |
| Shared with earlier WD variants | 25,701 | **0.2715** | 0.2696 | −0.0019 [−0.0035, −0.0004] |

The overall subject result slipped from 0.1050 to 0.1038, while object
MRR rose from 0.2330 to 0.2418; qualifier MRR stayed 0.4101. On the
exclusive cohort, subject MRR rose from 0.0356 to 0.0428 and object MRR
from 0.2343 to 0.2472. Thus the walk helps transfer to statements absent
from the previously examined WD variants, while its role-wise validation
gate still chooses a weaker subject mode on the shared cohort. This is a
limited gain, not a general benchmark win.

The [cold-link check](../examples/wd50k33_pair_walk_cold_links.json) found
zero exact training matches for the principal entity link of any WD50K_33
test statement. Its principal-role scores therefore measure recovery without
exact-link recall. The Tern combined test loop took 374.5 seconds versus
315.6 seconds for pair-only, and stored 143,574 unique principal links on
top of 253,077 pair-count entries. The independent verifier matched 36
sampled filtered all-entity test ranks across all 15 modes; the combined
log's first 12 modes exactly match the pair-only log.

![WD50K_33 pair-and-walk result](../examples/wd50k33_pair_walk_energy_summary.png)
![WD50K_33 transfer cohorts](../examples/wd50k33_pair_walk_transfer.png)

The [pair-only ranks](../examples/wd50k33_pair_path_energy_results.txt.gz),
[combined ranks](../examples/wd50k33_pair_walk_energy_results.txt.gz),
[summary](../examples/wd50k33_pair_walk_energy_summary.json), and
[cohort analysis](../examples/wd50k33_pair_walk_transfer.json) are included.

## Reproduce

Prepare the pinned StarE source files as in the
[WD50K report](wd50k100_all_roles.md#reproduce), using the
`wd50k_33/statements` directory. Then run:

```sh
mkdir -p /tmp/tern_wd50k33_source
for split in train valid test; do curl -L --fail "https://raw.githubusercontent.com/migalkin/StarE/b294b9e2cde97ab9e81d2736b7f1f0959c9fd98b/data/clean/wd50k_33/statements/$split.txt" -o "/tmp/tern_wd50k33_source/$split.txt"; done
uv run python examples/prepare_wd50k100_nary.py /tmp/tern_wd50k33_source /tmp/tern_wd50k33_all_roles --all-roles --dataset-name WD50K_33/statements
TERN_COMPILER=python uv run python -m tern.compiler examples/nary_pair_path_energy.tern --run -- /tmp/tern_wd50k33_all_roles 38123 994 38123 > examples/wd50k33_pair_path_energy_results.txt
gzip -n -9 examples/wd50k33_pair_path_energy_results.txt
TERN_COMPILER=python uv run python -m tern.compiler examples/nary_pair_walk_energy.tern --run -- /tmp/tern_wd50k33_all_roles 38123 994 38123 > examples/wd50k33_pair_walk_energy_results.txt
gzip -n -9 examples/wd50k33_pair_walk_energy_results.txt
uv run python examples/verify_nary_adaptive_path_ranks.py /tmp/tern_wd50k33_all_roles examples/wd50k33_pair_walk_energy_results.txt.gz --pair-walk
uv run python examples/summarize_nary_adaptive_paths.py /tmp/tern_wd50k33_all_roles examples/wd50k33_pair_path_energy_results.txt.gz --pair --output examples/wd50k33_pair_path_energy_summary.json
uv run python examples/summarize_nary_adaptive_paths.py /tmp/tern_wd50k33_all_roles examples/wd50k33_pair_walk_energy_results.txt.gz --pair-walk --baseline-log examples/wd50k33_pair_path_energy_results.txt.gz --output examples/wd50k33_pair_walk_energy_summary.json
uv run python examples/analyze_wd50k33_transfer.py /tmp/tern_wd50k33_source /tmp/tern_wd50k66_source /tmp/tern_wd50k100_source examples/wd50k33_pair_path_energy_results.txt.gz examples/wd50k33_pair_walk_energy_results.txt.gz --output examples/wd50k33_pair_walk_transfer.json
```
