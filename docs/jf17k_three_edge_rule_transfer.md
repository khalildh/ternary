# Three-link rule transfer to JF17K

The corrected integer Tern three-link rule from the
[FB-AUTO experiment](fbauto_three_edge_rule_results.md) was run on JF17K
without changing its rule family, minimum support of 10, path weighting,
or candidate energy. The [program](../examples/fbauto_three_edge_rule_corrected.tern)
learns path-type counts from the JF17K training graph and scores all 28,645
entities for every binary masked-role query. It uses exact filtered answer
sets and average tie rank. The source corpus's test set has been inspected
through prior work in this PR, so this is an **exploratory transfer test**.

| Binary query set | Queries | Fixed learned rule MRR | Frozen `w2` MRR | Frozen selected MRR |
| --- | ---: | ---: | ---: | ---: |
| Validation | 17,536 | 0.3522 | 0.2884 | — |
| Test | 20,834 | **0.3523** | 0.2904 | 0.2935 |

The learned rule exceeds the frozen selected score by **0.0588 MRR** on
binary test queries. A 2,000-resample paired bootstrap over the 10,417
binary test statements gives a 95% interval of **+0.0545 to +0.0629**.
Subjects score 0.3748 versus 0.3150 selected; objects score 0.3297 versus
0.2720 selected. A positive weighted path reaches 16,652 of 20,834 true
test targets. The [independent Python replay](../examples/verify_jf17k_three_edge_rule.py)
rebuilt the graph and rule counts and matched 24 sampled Tern ranks over
the complete 28,645-entity candidate set.

| Test ablation | MRR |
| --- | ---: |
| Learned rule | **0.3523** |
| Exclude paths using the direct endpoint link when learning support | 0.3472 |
| Unit weight for every three-link path | 0.2659 |

The learned rule exceeds unweighted paths by 0.0863 MRR; the paired
statement-bootstrap interval is +0.0831 to +0.0896. Removing possible
direct-link reuse from the support computation retains most of the gain.
This isolates useful learned path-type evidence rather than mere path count.

The model stores 101,460 directed labelled edges and 14,100 nonzero
rule-support entries after enumerating 20,163,856 training paths. The native
Tern executable processed all 17,536 validation and 20,834 test binary
queries in **30.76 seconds wall time**, including graph/rule construction and
file parsing. macOS `/usr/bin/time -l` measured **463,192,064 bytes maximum
resident set size** (about 442 MiB) for that full run. The source and data
structures remain sparse, but these observed resident bytes include runtime
container overhead, facts, filters, graph, and rule maps. A 256-query run
peaked at 414,810,112 bytes, so most memory is present before ranking the
whole query set. The [resource record](../examples/jf17k_three_edge_full_timed.resource.txt)
and [FB-AUTO timing record](../examples/fbauto_three_edge_full_timed.resource.txt)
are preserved.

This is a **binary relation-link result** on a hyper-relational benchmark.
The 50,000-plus qualifier queries are not scored by this new rule, and it has
not been integrated into the complete variable-arity memory. It cannot be
compared directly with RAM's published full-query JF17K MRR. The path
enumeration and all-entity ranking also grow with graph and vocabulary
size; this does not prove constant-time generation or arbitrary-arity
scaling.

The [matched summary](../examples/jf17k_three_edge_rule_summary.json),
[summarizer](../examples/summarize_jf17k_three_edge_rule.py),
[rank replay](../examples/jf17k_three_edge_rule_verify.json), and compressed
[learned](../examples/jf17k_three_edge_rule_all_binary.log.gz),
[support-excluded](../examples/jf17k_three_edge_no_direct_support_all_binary.log.gz),
and [unweighted](../examples/jf17k_three_edge_unweighted_all_binary.log.gz)
logs are committed. Reproduce the full Tern run with the pinned JF17K
adapter:

```sh
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/fbauto_three_edge_rule_corrected.tern --run -- \
  /tmp/tern_jf17k_nary 28645 823 28645 21000 10 \
  > /tmp/jf17k_three_edge_rule_all_binary.log
```
