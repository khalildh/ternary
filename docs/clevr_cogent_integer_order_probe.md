# Integer scene-order completion pilot

This pilot tests a different way to fill missing nine-role CLEVR-CoGenT
associations. Instead of using only learned transitivity implications, it
fits two integer order values for every object in a validation scene, one
for left/right and one for front/behind. The given object attributes and
observed spatial edges provide the inputs; no held-out relation is seen
while fitting. This is scene-local fitting, **not** a learned global n-ary
factor. It has no target-role marking and uses integers throughout.

For a scene with 25%, 50%, or 75% of unordered object pairs erased, each
observed comparison contributes one signed vote to the two order values.
Sixteen passes then update the values whenever an observed pair violates an
axis order or ties. A withheld pair is predicted only if both axes have
unequal fitted values. The predicted pair is correct only if both relation
labels match the full scene graph. The 25% and 50% erasure masks and seeds
match the earlier relation-memory protocol; valA and valB are evaluated
separately. Three seeds (20261124–20261126), 128 scenes per split and seed.

| Split | Pair erasure | Withheld pairs | Predicted | Both correct | Pair precision | Pair recall | Pair F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| valA | 25% | 2,059 | 1,672 | 1,026 | 0.614 | 0.498 | 0.550 |
| valB | 25% | 2,086 | 1,671 | 997 | 0.597 | 0.478 | 0.531 |
| valA | 50% | 4,158 | 3,218 | 1,789 | 0.556 | 0.430 | 0.485 |
| valB | 50% | 4,116 | 3,155 | 1,754 | 0.556 | 0.426 | 0.483 |
| valA | 75% | 6,254 | 4,300 | 1,974 | 0.459 | 0.316 | 0.374 |
| valB | 75% | 6,095 | 4,100 | 1,866 | 0.455 | 0.306 | 0.366 |

These are **physical-pair** scores. They are not directly comparable with the
previous nine-role answer-set F1, which deduplicates tuples from different
object pairs. The [rule-memory probe](clevr_cogent_relation_memory.md) had
zero false inferred relation facts on clean erasures, while this order model
makes many false pair claims. It should not replace that rule memory. When a
scene has few observed comparisons, a total order cannot be determined;
forcing a numeric order guesses unsupported relations.

The [Tern source](../examples/clevr_cogent_integer_order_probe.tern),
[all 18 raw results](../examples/clevr_cogent_integer_order_results.txt),
[summary script](../examples/summarize_clevr_cogent_integer_order.py), and
[summary JSON](../examples/clevr_cogent_integer_order_summary.json)
reproduce the pilot. After preparing the official scenes as described in the
[base experiment](clevr_cogent_relation_memory.md#reproduce), run:

```sh
for erasure in 25 50 75; do
  for seed in 20261124 20261125 20261126; do
    TERN_COMPILER=python uv run python -m tern.compiler \
      examples/clevr_cogent_integer_order_probe.tern --run -- \
      /tmp/tern_clevr_cogent_probe "$seed" "$erasure" 16
  done
done > examples/clevr_cogent_integer_order_results.txt
python3 examples/summarize_clevr_cogent_integer_order.py \
  examples/clevr_cogent_integer_order_results.txt \
  --output examples/clevr_cogent_integer_order_summary.json
```
