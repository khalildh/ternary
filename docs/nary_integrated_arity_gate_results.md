# Arity-aware gate result

The [pre-run plan](nary_integrated_arity_gate_plan.md) changed only
validation selection: one-cue and multi-cue queries now choose among the
same 17 integer energies separately. The
[audit script](../examples/summarize_nary_arity_gate.py) checked every
energy rank against the prior integrated run: **106,546** JF17K and
**17,459** FB-AUTO query rows per resplit matched exactly. Therefore any
score change below is from validation selection, not a changed memory or
candidate energy.

| Complete test set | Prior integrated MRR | Arity-aware gate MRR | Difference |
| --- | ---: | ---: | ---: |
| FB-AUTO resplit 903101 | 0.871699 | 0.871699 | 0 |
| FB-AUTO resplit 903102 | 0.866827 | 0.866827 | 0 |
| FB-AUTO resplit 903103 | 0.872336 | 0.872336 | 0 |
| JF17K | 0.531323 | **0.531645** | +0.000323 |

The JF17K paired statement-bootstrap 95% interval is +0.000208 to
+0.000438 across 2,000 resamples. The change is small: binary MRR moved
from 0.348784 to 0.348796; three-, four-, and five-role MRR each improved
by about 0.0003–0.0005. The rule energy was selected for 15,359 JF17K
test queries instead of 15,276. On FB-AUTO all query ranks stayed the same
despite a few mode-label differences where energies tied.

This ablation shows that coarser validation selection was not the main
constraint. It does not close the gap to RAM's published 0.539 full-query
JF17K MRR. All comparisons remain exploratory on previously inspected
source corpora. The [JF17K summary](../examples/jf17k_nary_arity_gate_summary.json)
and FB-AUTO summaries for [903101](../examples/fbauto_resplit_903101_arity_gate_summary.json),
[903102](../examples/fbauto_resplit_903102_arity_gate_summary.json), and
[903103](../examples/fbauto_resplit_903103_arity_gate_summary.json)
retain the query-level audit counts; the compressed full logs preserve all
ranks and selections.
