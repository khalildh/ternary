# Complete JF17K n-ary integration

The fixed [integrated Tern scorer](../examples/nary_integrated_three_edge_probe.tern)
learns two sparse integer structures from the same associations: cue-pair
weights for multiple cues and corrected, support-excluded three-link rules
for one cue. Validation selects one candidate energy per query kind/role.
The [audit](../examples/summarize_jf17k_nary_integrated_three_edge.py)
checked all 15 original energy columns against the frozen JF17K scorer on
all 38,973 validation and 67,573 test queries. It also matched the new
binary rule rank to its standalone Tern run on all **38,370** one-cue
queries across both splits. No rank mismatch was found.

| Complete JF17K test protocol | Filtered average-tie MRR | Hits@1 | Hits@10 |
| --- | ---: | ---: | ---: |
| Frozen 15-energy scorer | 0.5133 | 0.4305 | 0.6426 |
| Integrated 17-energy scorer | **0.5313** | **0.4527** | **0.6617** |

The +0.0181 MRR gain has a paired 2,000-resample statement-bootstrap 95%
interval of +0.0169 to +0.0193. The new model's worst-tie MRR is 0.5221;
the earlier JF17K log did not record worst-tie ranks, so there is no matched
worst-tie baseline comparison. The fixed three-link rule was selected for
15,276 test queries; the learned pair energy was selected for 6,732. Binary
test MRR rose from 0.2935 to 0.3488. Five-role test MRR rose from 0.8333 to
0.8482. The standalone binary rule scored 0.3523 on all binary queries;
the validation gate does not select it for every one.

The integrated result is **below** [RAM's published complete-query JF17K
MRR of 0.539](https://github.com/liuyuaa/RAM/blob/fb4de01ef1a8d26ce372e9c73b932b9928b6876b/README.md).
Its tie handling and development history also differ, so the
two numbers are context, not a claim of benchmark superiority. This corpus
and its test set were inspected in earlier work. The matched FB-AUTO RAM
resplit comparison is separate and still running.

The model builds 101,460 directed principal-link edges, 4,179
support-excluded rule entries, and 137,793 learned pair entries. The current
all-entity, 17-energy implementation took about 141 seconds for validation
and 238 seconds for test scoring in its concurrent run, excluding rule/pair
construction and file parsing. These are observed run times, not optimized
query latency. The graph and pair structures remain sparse, but the program
still ranks all 28,645 entities for every query and does not establish
arbitrary-arity scaling or context-length-independent work.

The [summary](../examples/jf17k_nary_integrated_three_edge_summary.json)
and [full compressed log](../examples/jf17k_nary_integrated_three_edge_full.log.gz)
retain the per-query ranks and validation decisions.
