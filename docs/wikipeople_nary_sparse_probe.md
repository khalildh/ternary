# WikiPeople-n: first variable-arity memory benchmark probe

This is a diagnostic test of sparse n-ary retrieval on the official
[WikiPeople-n](https://github.com/gsp2014/WikiPeople) train/validation/test
split. It asks whether additional roles in a fact improve prediction of its
missing tail entity. It is **not** a leaderboard score or a trained n-ary
factor model. The purpose is to establish a real-data, reproducible baseline
before adding learned factors to the Tern memory.

## Data and evaluation

The [adapter](../examples/prepare_wikipeople_nary.py) uses official repository
commit `c8549734a774365000b92ed3b22a3b411572f4d1`, with SHA-256 hashes
of each source file written to a local manifest. It retains only source
facts of arity at least three: **35,546 train, 4,248 validation, and 4,264
test** facts. The underlying files are not committed. There are no identical
complete facts shared between the adapted train and validation/test splits.

Each fact contains a predicate-specific head role, a predicate-specific tail
role, and one or more qualifier role/value pairs. The tail entity is hidden;
the head and all qualifier values are supplied. Repeated qualifier values
remain separate entries. There are 240 distinct role labels and 19,456
distinct values across the three original splits; IDs are a deterministic
encoding only. The Tern model builds its index **only from training facts**.

For each target role, candidates are the distinct tail values seen for that
role in training. Thus 217/4,264 test targets are out of this candidate
vocabulary. Candidate scores are integers. The Tern program ranks all
candidates for that target role, assigns average rank to exact ties, and
places an unseen target after the domain. MRR in the summary is the mean of
reciprocal average ranks; Hits@1 and Hits@10 also use average ranks. This is
**not** the official filtered ranking against all entities. In particular,
the role-restricted domain makes the numbers easier than the official task
and prevents direct comparison to published model scores.

The [Tern probe](../examples/wikipeople_nary_sparse_probe.tern) compares four
scores, all using the same training facts and candidate domain:

1. **Frequency:** count of each tail under its target role.
2. **Head:** whether a training fact has this head and candidate tail;
   frequency breaks ties.
3. **Any-role overlap:** the largest number of cue entries shared with any
   training fact for that candidate tail; frequency breaks ties. The matched
   training fact need not have the same head.
4. **Joint overlap:** the largest cue overlap with a *single training fact
   that has the same head*; frequency breaks ties.

These are distinct integer evidence functions, not a fusion of separately
computed ranks. The last two can use all supplied roles, but no factor is
learned from contrastive examples and neither can propose a tail absent from
the training candidate domain.

## Results

![Tail prediction by fact arity](../examples/wikipeople_nary_sparse_probe_summary.png)

| Test slice | Facts | Frequency MRR | Head MRR | Any-role MRR | Joint MRR |
| --- | ---: | ---: | ---: | ---: | ---: |
| All arities ≥3 | 4,264 | 0.153 | **0.252** | 0.211 | 0.251 |
| 3 roles | 2,562 | 0.198 | **0.311** | 0.253 | 0.294 |
| 4 roles | 1,414 | 0.082 | 0.162 | 0.133 | **0.184** |
| 5 roles | 235 | 0.106 | 0.174 | **0.225** | 0.207 |

The four-role and five-role comparisons are useful but are not a model
selection claim; the five-role slice has only 235 test facts. Six or more
roles have only 53 test facts combined. On **validation**, head and joint
MRR were 0.253789 and 0.253838, effectively tied. On test they were 0.251780
and 0.250742. Head-only retrieval also won test Hits@1: **17.7%** versus
**17.0%** for joint, **12.5%** for any-role, and **8.3%** for frequency.
Joint gave slightly better test Hits@10 than head, **38.8% vs 38.3%**.
In a paired 2,000-resample bootstrap over test facts, joint minus head MRR
was −0.001 overall (95% interval −0.005 to 0.003), +0.022 for four-role
facts (0.013 to 0.030), and +0.033 for five-role facts (0.011 to 0.057).
These intervals describe variation over sampled facts; related facts can
share entities, so they are not an independent-entity guarantee.

The direct lesson is that extra roles are informative in some higher-arity
facts, but using them mechanically can make prediction worse. Any-role
overlap mixes evidence from unrelated facts; requiring the same head avoids
much of that error, yet the fixed rule still fails to improve the aggregate
result. The current system therefore has **not beaten a published n-ary
benchmark**. It has established a real-data baseline and exposed the
particular decision a learner needs to make: when a qualifier is reliable
evidence for a tail, and when it should be ignored.

## Cost and next model

The adapted training facts contain 89,630 cue entries and 285,898 integer
fields including target labels and row lengths. A packed 32-bit payload for
those fields is **1.14 MB**; 89,630 posting row IDs add **0.36 MB**. This
excludes posting keys, value/role dictionaries, frequency tables, allocation
overhead, and the Tern/Python runtime. It is a storage lower bound, **not
measured resident memory**. The saved run recorded a mean of about 0.38 ms
per test query in Tern's Python backend, including retrieval and ranking
over the role-specific domain but excluding parsing and index construction.
It is not a native Tern speed claim.

The next fair test is a Tern learner that uses contrastive tail replacements
to learn integer weights for head and qualifier conjunctions, while keeping
the same official split and a separate validation set for model selection.
It should evaluate the official all-entity filtered protocol and report
accuracy, memory, and latency together. The current sparse index can supply
candidates, but its recall ceiling must also be measured against the full
entity domain.

A [follow-up Tern experiment](wikipeople_nary_learned_gate.md) tests integer
contrastive weights and a validation-selected arity gate on this same split.

## Reproduce

```sh
git clone https://github.com/gsp2014/WikiPeople.git /tmp/tern_wikipeople_benchmark
git -C /tmp/tern_wikipeople_benchmark checkout c8549734a774365000b92ed3b22a3b411572f4d1
uv run python examples/prepare_wikipeople_nary.py /tmp/tern_wikipeople_benchmark/WikiPeople-n /tmp/tern_wikipeople_nary_probe
TERN_COMPILER=python uv run python -m tern.compiler examples/wikipeople_nary_sparse_probe.tern --run -- /tmp/tern_wikipeople_nary_probe 19456 > examples/wikipeople_nary_sparse_probe_results.txt
uv run python examples/summarize_wikipeople_nary_sparse.py examples/wikipeople_nary_sparse_probe_results.txt /tmp/tern_wikipeople_nary_probe/manifest.json --output examples/wikipeople_nary_sparse_probe_summary.json
```

Use the pinned commit above for exact reproduction. The adapter records
the source SHA-256 hashes in its manifest. The [raw Tern ranks](../examples/wikipeople_nary_sparse_probe_results.txt),
[summary JSON](../examples/wikipeople_nary_sparse_probe_summary.json), and
[plot](../examples/wikipeople_nary_sparse_probe_summary.png) are committed.
