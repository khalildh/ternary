# WD50K_100: second-dataset check of sparse cue–tail factors

The [WikiPeople-n factorized memory](wikipeople_nary_factorized_counts.md)
improved tail prediction over a head-only control. This test applies the
**same fixed integer score**—head coefficient 8, qualifier coefficient 2,
frequency coefficient 1—to a different source without tuning on its test
split. Its result both confirms a useful cue–tail signal and exposes a
failure of the fixed weighting.

## Source and method

The [adapter](../examples/prepare_wd50k100_nary.py) reads the statement
files in the [StarE WD50K_100 dataset](https://github.com/migalkin/StarE/tree/master/data/clean/wd50k_100/statements),
pinned to commit `b294b9e2cde97ab9e81d2736b7f1f0959c9fd98b` and
SHA-256 hashes in the local manifest. It preserves the official 22,738
train, 3,279 validation, and 5,297 test statements. Each has a subject,
predicate, object, and at least one qualifier role/value pair. The tail
object is hidden; the subject and all qualifiers are supplied.

The same [Tern model](../examples/wikipeople_nary_factorized_counts.tern)
learns 46,505 sparse `(target role, cue role/value, candidate tail)` count
entries from training statements. It also stores 7,438 target-role/tail
frequencies. No WD50K labels set the coefficients. The controls use head
plus prior, or qualifiers plus prior. Evaluation ranks against all **18,791
entity IDs** in these statement splits and filters alternative known
correct tails for an exact cue across train, validation, and test. The
independent [rank verifier](../examples/verify_wikipeople_global_ranks.py)
matched 50 sampled test ranks for all three scorers.

This remains a **tail-only slice**, not StarE's full published protocol,
which includes other masked positions. It also inherits exploratory model
development from the earlier WikiPeople test. The source statements and
prepared integer data are not committed.

## Results

![WD50K_100 filtered tail prediction](../examples/wd50k100_factorized_counts_summary.png)

| Filtered all-entity tail score | Head only | Factorized | Qualifiers only |
| --- | ---: | ---: | ---: |
| Validation MRR | 0.167 | **0.202** | 0.175 |
| Test MRR | 0.091 | 0.130 | **0.190** |
| Test Hits@1 | 3.1% | 5.3% | **10.2%** |
| Test Hits@10 | 27.8% | 31.7% | **38.6%** |

Factorized cue evidence improved test MRR over its matched head-only
control by **0.0394**; a paired 2,000-resample bootstrap over test facts
gave a fact-level 95% interval of **0.0355 to 0.0432**. It did **not** beat
qualifiers alone on test. Validation would have preferred the factorized
score, so choosing among these three scores using validation would not
have predicted the test winner.

The observed shift is substantial even within frequent target roles. For
example, target role `P1411_t` (encoded ID 97) has 845 validation facts and
1,783 test facts:
its head-only MRR changes from 0.268 to 0.077, while qualifier-only MRR
changes from 0.234 to 0.221. We have not established the cause of this
shift. It shows that a fixed head/qualifier balance is unreliable on this
split. The result supports **transfer of a sparse qualifier signal**, not
robust transfer of the particular coefficients or a published benchmark win.

The packed cue–tail key/count payload would be about 0.56 MB at 64-bit
keys and 32-bit counts, excluding hash-table overhead, dictionaries,
role domains, frequency entries, exact records, and evaluation filters.
The saved Python-backend Tern run timed all three scores and both rank
protocols at about 0.17 ms per test query. Neither figure is measured
resident memory or isolated native inference latency.

## Reproduce

Download the three pinned statement files from the StarE commit above into
`/tmp/tern_wd50k100_source`, then run from the repository root:

```sh
mkdir -p /tmp/tern_wd50k100_source
for split in train valid test; do curl -L --fail "https://raw.githubusercontent.com/migalkin/StarE/b294b9e2cde97ab9e81d2736b7f1f0959c9fd98b/data/clean/wd50k_100/statements/$split.txt" -o "/tmp/tern_wd50k100_source/$split.txt"; done
uv run python examples/prepare_wd50k100_nary.py /tmp/tern_wd50k100_source /tmp/tern_wd50k100_probe
TERN_COMPILER=python uv run python -m tern.compiler examples/wikipeople_nary_factorized_counts.tern --run -- /tmp/tern_wd50k100_probe 18791 542 > examples/wd50k100_factorized_counts_results.txt
uv run python examples/verify_wikipeople_global_ranks.py /tmp/tern_wd50k100_probe examples/wd50k100_factorized_counts_results.txt
uv run python examples/summarize_wikipeople_factorized.py examples/wd50k100_factorized_counts_results.txt /tmp/tern_wd50k100_probe/manifest.json --output examples/wd50k100_factorized_counts_summary.json
```

The [raw Tern ranks](../examples/wd50k100_factorized_counts_results.txt),
[summary JSON](../examples/wd50k100_factorized_counts_summary.json), and
[plot](../examples/wd50k100_factorized_counts_summary.png) are committed.

An [all-role follow-up](wd50k100_all_roles.md) masks subject, object, and
qualifier entity values in the same statements.
