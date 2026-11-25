# WikiPeople-n: factorized sparse cue–tail memory

Follow-up: [adaptive path energies for all entity-valued roles](nary_adaptive_path_energy.md).

This follow-up to the [sparse retrieval probe](wikipeople_nary_sparse_probe.md)
tests whether a variable-arity cue can gain useful evidence from qualifiers
**across different training facts**. The model and evaluation run in
[Tern](../examples/wikipeople_nary_factorized_counts.tern) with integer counts
and scores. A separate [same-head qualifier-reliability test](../examples/wikipeople_nary_role_reliability.tern)
was negative and is reported below.

## Model

The training split contains 35,546 WikiPeople-n facts of arity at least
three. For each target tail role, cue role/value, and tail value, the model
counts training co-occurrences. It also counts tail frequencies. This is a
**sparse factorization into cue–tail associations**: a new query can add
evidence from qualifiers that were seen in separate facts, even if no
single training fact matches the whole query. It accepts any number of
qualifier entries. It cannot predict a target never seen in training, and
it does not learn interactions *between* qualifiers.

The fixed integer energy for a candidate tail is

```text
8 × bucket(head, tail)
  + 2 × sum over supplied qualifiers bucket(qualifier, tail)
  + bucket(tail frequency)
```

Here `bucket(c) = min(8, floor(log2(c)) + 1)` for positive integer counts,
and zero for `c=0`. The coefficients 8, 2, and 1 were fixed for this probe;
they are not gradient-trained weights. Controls use head plus prior, or
qualifiers plus prior. All rank calculations and exact-score ties are done
in Tern. This is one candidate energy, not a combination of separate ranks.

## Evaluation

The [adapter](../examples/prepare_wikipeople_nary.py) keeps the official
train/validation/test split at pinned repository commit
`c8549734a774365000b92ed3b22a3b411572f4d1` and records the source
file hashes. It retains facts of arity ≥3 and predicts only the tail entity.
The earlier role-restricted candidate domain is reported for comparison.

A stricter tail-only evaluation ranks against **all 28,043 entity IDs** in
the full WikiPeople-n source, including entities found only in binary facts.
For an exact cue, it filters other known correct tails across train,
validation, and test. This follows the standard filtered-rank idea described
in the [GRAN n-ary evaluation paper](https://aclanthology.org/2021.findings-acl.35.pdf).
An independent [verifier](../examples/verify_wikipeople_global_ranks.py)
recomputed 50 sampled test ranks with a full 28,043-candidate loop and
matched all three Tern scorers. The verifier does no training.

This is still a **tail-only, arity ≥3 slice**, not the published all-role,
mixed-arity leaderboard protocol. The test set was examined during earlier
model development, so these results are exploratory rather than a fresh
one-shot final benchmark. A new dataset is needed for confirmation.

## Results

![Factorized sparse tail prediction](../examples/wikipeople_nary_factorized_counts_summary.png)

| Test metric, filtered 28,043-entity ranking | Head only | Factorized cue–tail | Qualifiers only |
| --- | ---: | ---: | ---: |
| MRR | 0.261 | **0.297** | 0.210 |
| Hits@1 | 19.2% | **22.6%** | 12.1% |
| Hits@10 | 38.6% | **42.5%** | 34.4% |

The factorized model improves MRR over its matched head-only control by
**0.0365**. A paired 2,000-resample bootstrap across the 4,264 test facts
gave a 95% interval of **0.0313 to 0.0416**. Facts can share entities, so
the interval describes fact-level variation rather than independent-entity
uncertainty. It improved MRR for three-role facts (0.323→0.363), four-role
facts (0.168→0.189), and five-role facts (0.180→0.260; only 235 test facts).
On the earlier role-restricted diagnostic, it scored 0.286 MRR versus
0.251 for its head-only control and 0.261 for the prior arity gate. The
stronger filtered all-entity numbers partly reflect removal of alternative
known true tails; they should not be compared directly with unfiltered
numbers.

The separate qualifier-reliability model learned integer odds-lift weights
for predicate/qualifier-role pairs from pairs of training facts sharing a
head. Only 27 pairs had at least 20 matching-qualifier comparisons; 20
weights were negative, three positive, and four neutral. Its test MRR was
**0.250**, below head-only retrieval. The factorized model's success comes
from transferring cue–tail evidence across heads, not from that local
reliability rule.

## Cost and limits

The Tern model stored **70,059 distinct cue–tail count entries** and 7,474
role–tail frequency entries. Packed 64-bit keys and 32-bit counts for the
cue–tail entries would require about **0.84 MB of payload**, plus roughly
0.06 MB for frequency entries and 0.11 MB for the entity candidate IDs.
That excludes hash-table overhead, dictionaries, role domains, evaluation
filters, and any exact observed-fact record; it is **not resident memory**.
The saved Tern Python-backend run spent about **0.41 ms per test query**
computing all three scorers and both candidate protocols. It is not a
single-score production latency or native Tern benchmark.

The model has a useful variable-arity readout, but its learned statistics
are pairwise. The next test should add a bounded higher-order factor for
qualifier interactions and run the same evaluation on a **new** dataset,
then compare with an official published protocol before claiming a
benchmark win.

## Reproduce

Prepare the data as in the [first probe](wikipeople_nary_sparse_probe.md#reproduce),
then run from the repository root:

```sh
TERN_COMPILER=python uv run python -m tern.compiler examples/wikipeople_nary_factorized_counts.tern --run -- /tmp/tern_wikipeople_nary_probe 19456 240 > examples/wikipeople_nary_factorized_counts_results.txt
TERN_COMPILER=python uv run python -m tern.compiler examples/wikipeople_nary_role_reliability.tern --run -- /tmp/tern_wikipeople_nary_probe 19456 240 > examples/wikipeople_nary_role_reliability_results.txt
uv run python examples/verify_wikipeople_global_ranks.py /tmp/tern_wikipeople_nary_probe examples/wikipeople_nary_factorized_counts_results.txt
uv run python examples/summarize_wikipeople_factorized.py examples/wikipeople_nary_factorized_counts_results.txt /tmp/tern_wikipeople_nary_probe/manifest.json --output examples/wikipeople_nary_factorized_counts_summary.json
```

The [Tern ranks](../examples/wikipeople_nary_factorized_counts_results.txt),
[summary JSON](../examples/wikipeople_nary_factorized_counts_summary.json),
[plot](../examples/wikipeople_nary_factorized_counts_summary.png), and
[negative-control log](../examples/wikipeople_nary_role_reliability_results.txt)
are committed. The dataset files stay outside the repository.

The [second-dataset WD50K_100 check](wd50k100_factorized_counts.md) applies
the same fixed coefficients and documents where they fail to transfer.
