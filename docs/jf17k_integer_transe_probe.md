# Integer shared-state probe for JF17K

The [arity audit](jf17k_arity_gap.md) identified binary link prediction as
the main full-benchmark gap. This Tern-only probe tests an integer
translation model as a direct learned candidate energy. Every entity has a
shared width-32 integer vector, and each of 322 principal target roles has an
integer translation vector. Training uses the 61,104 source training
statements, including n-ary statements' principal entity links. It samples
eight corrupted candidates per update, trains a margin-ranking loss with
integer sign gradients, and clips components to −8…8. Only source-training
links are used to reject known-positive negatives.

The model has 916,640 entity components and 10,304 relation components.
Those would occupy about 0.88 MiB at one byte per component, though Tern's
actual list-based runtime representation is larger. The probe ranks the full
28,645-entity vocabulary for the first 256 binary validation queries and
uses the same filtered answer sets as the sparse memory.

| Score on identical 256 queries | Filtered MRR | Hits@1 |
| --- | ---: | ---: |
| Sparse relation plus cross-relation path | **0.2918** | **0.1797** |
| Integer translation, 20 epochs | 0.0676 | 0.0352 |
| Integer translation, 100 epochs | 0.0755 | 0.0313 |

The first version of this probe accidentally mutated the shared zero-vector
default used by unseen relations. Tern lists are references, so that changed
subsequent relation initialization. A later audit found another alias case:
self-links shared the head and tail list, and a sampled negative could equal
the other positive endpoint. The final source allocates an independent zero
vector per new relation, combines self-link gradients, and excludes both
positive endpoints from the negative sample. The table and committed logs
are from reruns with all fixes. Earlier 0.0509/0.0437 and 0.0658/0.0985
MRR figures are invalid. Longer training improved the corrected model only
slightly, and direct integer TransE is a poor
replacement for the sparse memory in this setup. This is a bounded negative
result for one score family and optimizer, not a claim that learned shared
states cannot help. No JF17K test query was evaluated by this probe. A
candidate-level learner that retains the sparse evidence and learns a richer
interaction is still needed.

The [Tern source](../examples/jf17k_integer_transe_probe.tern),
[20-epoch log](../examples/jf17k_integer_transe_20epochs_results.txt),
[100-epoch log](../examples/jf17k_integer_transe_100epochs_results.txt),
[summary](../examples/jf17k_integer_transe_probe_summary.json), and
[comparison script](../examples/analyze_jf17k_integer_transe_probe.py)
reproduce the result. With the pinned JF17K adapter:

```sh
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/jf17k_integer_transe_probe.tern --run -- \
  /tmp/tern_jf17k_nary 28645 32 20 61104 256 20261125 8 8 \
  > examples/jf17k_integer_transe_20epochs_results.txt
TERN_COMPILER=python uv run python -m tern.compiler \
  examples/jf17k_integer_transe_probe.tern --run -- \
  /tmp/tern_jf17k_nary 28645 32 100 61104 256 20261125 8 8 \
  > examples/jf17k_integer_transe_100epochs_results.txt
python3 examples/analyze_jf17k_integer_transe_probe.py \
  examples/jf17k_pair_walk_multicue_cross_results.txt.gz \
  examples/jf17k_integer_transe_20epochs_results.txt \
  examples/jf17k_integer_transe_100epochs_results.txt \
  --data /tmp/tern_jf17k_nary \
  --output examples/jf17k_integer_transe_probe_summary.json
```
