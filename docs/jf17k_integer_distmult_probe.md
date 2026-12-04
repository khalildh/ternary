# Integer diagonal bilinear pilot on JF17K

This follow-up tests whether a relation-specific bilinear interaction is a
better learned candidate representation than the [integer translation
pilot](jf17k_integer_transe_probe.md). It is trained and evaluated in Tern
with integer vectors and integer sign updates; Python only aggregates ranks.
Each entity shares a width-32 vector across relations. For a binary link
`(head, role, tail)`, the score is the sum of
`head[d] * relation[d] * tail[d]` over dimensions. The 322 principal-role
vectors are learned separately, but entity vectors are reusable states.

Training uses all 61,104 source training statements for 20, 100, or 500
shuffled epochs. Each step samples eight possible corruptions, rejects
training-positive links and either positive endpoint, and trains against the
highest-scoring remaining negative with an integer margin of 32. Component
values are clipped to ±8. Self-links combine gradients for the shared head
and tail vector. Seed 20261125 fixes initialization, shuffle, and sampling.
All 28,645 entities are ranked for the same first 256 binary validation
queries as the translation pilot, with the same exact filtered alternatives.
No test query enters training or this diagnostic.

| Candidate energy | Epochs | Filtered validation MRR | Hits@1 |
| --- | ---: | ---: | ---: |
| Sparse cross-relation memory | — | **0.2918** | **0.1797** |
| Integer translation | 20 | 0.0676 | 0.0352 |
| Integer translation | 100 | 0.0755 | 0.0313 |
| Integer bilinear | 20 | 0.0452 | 0.0195 |
| Integer bilinear | 100 | 0.0756 | 0.0273 |
| Integer bilinear | 500 | 0.0659 | 0.0273 |

The bilinear learner peaks at 100 epochs on this one validation slice and
then drops. Even an unattainable per-query oracle choosing between the
100-epoch bilinear rank and the sparse rank reaches only **0.3090 MRR**.
That oracle is a diagnostic ceiling for these two *finished* scorers, not a
proposed rank-combination method.

The sparse method has almost no signal on the **31/256** targets never seen
in their requested role during training (MRR 0.00007). Bilinear training
raises that to only 0.0053. On the other 225 queries, sparse MRR is 0.3320
and bilinear MRR is 0.0853. Thus the present embedding does not provide the
missing generalization either for cold role targets or for seen-role targets.
The training set is small relative to the 28,645-entity vocabulary, and this
simple sign-gradient objective is only one possible optimizer. These results
rule out this particular pilot, not learned shared states in general.

The [Tern source](../examples/jf17k_integer_distmult_probe.tern),
[20-epoch log](../examples/jf17k_integer_distmult_20epochs_results.txt),
[100-epoch log](../examples/jf17k_integer_distmult_100epochs_results.txt),
[500-epoch log](../examples/jf17k_integer_distmult_500epochs_results.txt), and
[matched summary](../examples/jf17k_integer_dense_probe_summary.json) are
committed. The [summary script](../examples/analyze_jf17k_integer_transe_probe.py)
verifies all compared runs use identical query indices. With the pinned
JF17K adapter:

```sh
for epochs in 20 100 500; do
  TERN_COMPILER=python uv run python -m tern.compiler \
    examples/jf17k_integer_distmult_probe.tern --run -- \
    /tmp/tern_jf17k_nary 28645 32 "$epochs" 61104 256 20261125 32 8 \
    > "examples/jf17k_integer_distmult_${epochs}epochs_results.txt"
done
python3 examples/analyze_jf17k_integer_transe_probe.py \
  examples/jf17k_pair_walk_multicue_cross_results.txt.gz \
  examples/jf17k_integer_transe_20epochs_results.txt \
  examples/jf17k_integer_transe_100epochs_results.txt \
  examples/jf17k_integer_distmult_20epochs_results.txt \
  examples/jf17k_integer_distmult_100epochs_results.txt \
  examples/jf17k_integer_distmult_500epochs_results.txt \
  --data /tmp/tern_jf17k_nary \
  --output examples/jf17k_integer_dense_probe_summary.json
```
