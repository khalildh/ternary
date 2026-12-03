# Where the JF17K n-ary memory falls short

The [17-energy JF17K model](jf17k_cross_relation_walk.md) scores 0.5191
filtered test MRR, below RAM's published 0.539. The
[arity audit](../examples/jf17k_arity_gap.json) compares it with the prior
16-energy model on exactly the same 67,573 test queries:

| Query group | Queries | Previous MRR | Current MRR |
| --- | ---: | ---: | ---: |
| Binary | 20,834 | 0.2935 | **0.3022** |
| Arity 3–6 | 46,739 | 0.6158 | 0.6158 |

The cross-relation term improved almost exclusively binary subject and object
queries. Three-role and larger queries already have more evidence, but their
score did not change materially. If the arity-3+ score stayed fixed, binary
MRR would need to rise by roughly **0.065** to lift the full average from
0.5191 past 0.539. That is a target calculation, not a prediction.

The [17-mode oracle audit](../examples/jf17k_seventeen_mode_oracle.json)
finds 0.5459 test MRR when it uses the true answer to select the best of the
17 current energies separately for every query. This is unattainable in
deployment, only about 0.007 above RAM's number, and much higher than the
validation-selected 0.5191. Mode selection has little remaining margin for a
convincing win. A candidate representation that learns across entities and
relations is the next test, with binary queries as the first diagnostic and
the unchanged full protocol as the final check.

The audit is reproducible with
[`analyze_jf17k_arity_gap.py`](../examples/analyze_jf17k_arity_gap.py) and
[`analyze_nary_mode_oracle.py`](../examples/analyze_nary_mode_oracle.py):

```sh
python3 examples/analyze_jf17k_arity_gap.py \
  /tmp/tern_jf17k_nary/manifest.json \
  examples/jf17k_pair_walk_multicue_results.txt.gz \
  examples/jf17k_pair_walk_multicue_cross_results.txt.gz \
  --output examples/jf17k_arity_gap.json
python3 examples/analyze_nary_mode_oracle.py \
  examples/jf17k_pair_walk_multicue_cross_results.txt.gz \
  /tmp/tern_jf17k_nary/manifest.json \
  --modes f0 f1 f1tn q0 q1 q1tn p1 p2 p4 up1 up2 up4 \
          w1 w2 qw1 mcs cross \
  --output examples/jf17k_seventeen_mode_oracle.json
```
