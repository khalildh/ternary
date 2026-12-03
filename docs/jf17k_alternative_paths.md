# Two alternatives to the JF17K binary scorer

The [arity audit](jf17k_arity_gap.md) showed that the main gap to RAM's
reported JF17K score is binary entity prediction. These Tern-only, integer
pilots tried two different sources of binary candidate evidence on validation.
Neither improves the existing model. No new test split was used.

## Candidate popularity correction

The existing sparse energy adds a bucketed target-role frequency prior to
relation-specific cue support, a relation walk, and a cross-relation walk. A
highly frequent candidate can therefore win without strong cue evidence.
The [degree-correction probe](../examples/nary_degree_corrected_probe.tern)
held the other evidence fixed and changed that prior's coefficient to −2,
−1, 0, or +2. This changes a **single candidate energy**; it does not merge
ranked lists. All original 15 mode ranks matched the earlier cross-relation
probe exactly for the first 5,001 validation queries.

| Target kind | Queries | Existing `cr2` MRR | Best corrected MRR |
| --- | ---: | ---: | ---: |
| Subject | 1,978 | **0.40754** | 0.39842 (+2 prior) |
| Object | 1,978 | **0.35616** | 0.35513 (−1 prior) |

The other 1,045 queries in this slice target qualifier values. The correction
was a binary diagnostic; this result does not measure full benchmark MRR.

## Learned typed two-hop paths

The [typed-path probe](../examples/jf17k_typed_path_probe.tern) builds a
training-only directed graph of principal links. For each path with relation
labels `(r1, r2)`, it counts how often its endpoints also have a target-role
link. It scores candidate endpoints using the integer conditional frequency
of that target role. An exact observed direct link and a role-frequency prior
are optional terms in the same candidate score. The probe ranks all 28,645
entities on the **same first 256 binary validation queries** used for the
integer translation diagnostic.

Only **4/256** correct targets have any two-hop path through the bounded
training graph, before rule support is considered. Three get nonzero learned
path evidence. Relaxing minimum rule support from 10 to 1 does not expand
that coverage. The path-only filtered MRR is **0.0118**. Adding direct-link
and frequency evidence yields 0.1719 MRR at support 10 and 0.1569 at
support 1; the existing sparse cross-relation method scores **0.2918** on
these same 256 queries. The new path feature cannot solve this gap because
almost every correct target is unreachable by that path length. The direct
links in this pilot are training-only records and are not proof of held-out
membership.

The [summary JSON](../examples/jf17k_alternative_paths_summary.json),
[summary script](../examples/summarize_jf17k_alternative_paths.py),
[compressed popularity ranks](../examples/jf17k_degree_corrected_5001_results.txt.gz),
and [strict](../examples/jf17k_typed_path_256_results.txt) and
[permissive](../examples/jf17k_typed_path_256_permissive_results.txt) path
logs preserve the checks. Reproduce after preparing the pinned JF17K data:

```sh
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/nary_degree_corrected_probe.tern --run -- \
  /tmp/tern_jf17k_nary 28645 823 28645 5001 \
  > /tmp/jf17k_degree_5001.txt
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/jf17k_typed_path_probe.tern --run -- \
  /tmp/tern_jf17k_nary 28645 823 28645 256 10 \
  > examples/jf17k_typed_path_256_results.txt
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/jf17k_typed_path_probe.tern --run -- \
  /tmp/tern_jf17k_nary 28645 823 28645 256 1 \
  > examples/jf17k_typed_path_256_permissive_results.txt
python3 examples/summarize_jf17k_alternative_paths.py \
  examples/jf17k_cross_relation_probe_results.txt.gz \
  /tmp/jf17k_degree_5001.txt \
  examples/jf17k_typed_path_256_results.txt \
  examples/jf17k_typed_path_256_permissive_results.txt \
  --output examples/jf17k_alternative_paths_summary.json
```
