# Does feedback normalization transfer?

This follow-up to the [FERN pilot](fern_probe.md) separates two questions.
Can a moving query stay on track when its memory changes? Can anchoring a
language model to the original input make additional passes useful?

The [integer follow-up](fern_integer.md) tests compiled actor execution and
a separate byte model built on Tern’s reference trainer.

## Larger graphs and changing memory

We doubled the number of nodes from 16 to 32 and the residual width from 32
to 64. Each seed trains a fresh integer GraphTrainer for 800 updates with
eight cycles per update and four supervised hops. This is a smaller training
budget than the 2,000 updates in the pilot. Within each seed all feedback
policies use the same trained weights. Both tasks start on the same 128
held-out graphs for each seed. No training graph/start pair reappears in the
evaluation, including at table changes.

- **Static** follows a 32-node cycle for eight laps.
- **Changing** replaces the entire successor table with an independently
  sampled cycle after every 13 hops, for 19 replacements. The correct walk
  continues from the current node. The evaluator refreshes the memory keys
  and values, preserving the model's own latent query and reset schedule.
  The first lookup against the new table occurs at hop 14.

The normalization policy rescales the query to unit L2 length with integer
rounding between steps. The reset controls periodically replace it with the
embedding of the model's predicted node. The evaluator never supplies the
true current node to correct the model. Tests compare each query state and
logit against a full forward that rebuilds all rows, including when a reset
and table replacement coincide.

### Complete trajectories out of 384 per task

Each cell counts the graph and seed pairs with every prediction correct
through the given hop. Three seeds share the same 128 evaluation graphs.
The static and changing conditions have identical inputs through hop 13.

| Feedback | Hop 4 | Hop 12 | Static hop 256 | Changing hop 256 |
| --- | ---: | ---: | ---: | ---: |
| Unmodified | 375 | 0 | 0 | 0 |
| Reset every eight | 375 | 4 | 0 | 0 |
| Reset every two | 384 | 384 | 384 | 384 |
| Reset every step | 384 | 384 | 384 | 384 |
| Normalize only | 384 | 384 | 384 | 384 |

Normalization maintained all trajectories even through the table changes.
The eight-step reset succeeded in the smaller pilot and failed here. A
two-step reset tied normalization. The original recurrence already failed
before the first memory change, so the failures cannot be attributed to
the replacement itself. The 32-node experiment also changed training
budget and width. It cannot isolate the effect of graph size alone.

Use norm-only feedback as a candidate for this integer actor when keeping
a continuous query matters. Verify it on the intended task before replacing
discrete feedback. The task has fixed source IDs and routing, and changes
are supplied as whole tables. It does not test discovering which facts
changed, reconstructing memory from prose or choosing when to refresh.

[Graph results and training curves](results/fern_probe/transfer_graphs.json)

## Larger byte model

The upstream FERN model now has width 128, twice the pilot width. The
anchor model has 592,008 parameters, up from 156,744. All three variants
use balanced dual-bank attention, a 16-byte live window, one prelude, two
recurrent layers and one coda. At each seed the same 256 updates, batches,
AdamW settings and cycling depths 1–4 train each variant from scratch.
Each run processes 65,536 input byte positions sampled with replacement
from Tern's integer hybrid documentation. The larger model may be
undertrained at this budget.

- **Anchor** uses the upstream learned projection of the normalized state
  plus the original input representation.
- **Projection only** uses the same parameter count, initial weights,
  projected state, scale from the original input and attention computation.
  It substitutes zero for the additive input on repeated passes. This
  matches the main matrix work. It does not imply identical wall time.
- **Normalize only** uses the upstream cumulative normalization option
  without a learned projection. Its parameter count is lower.

We evaluate held-out bytes 4096 through 5120 inclusive in each of
`docs/long_context.md` and `docs/chat.md`. Both input lengths predict the
same 1,024 targets per document. The evaluator checks the shared multi-depth
forward against a separate four-pass forward. Scores average across three
seeds and two passages. These short passages come from related technical
documents. The comparison does not measure general knowledge or the
performance of a live Tern training run.

### Mean next-byte loss in nats

Lower values are better. Column labels give the number of recurrent passes.

| Bytes | Feedback | 1 | 4 | 16 | 64 | 128 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 64 | Anchor | 2.465 | 2.465 | 2.468 | 2.468 | 2.468 |
| 64 | Projection only | 2.519 | 2.577 | 2.776 | 2.935 | 2.948 |
| 64 | Normalize only | 2.487 | 2.491 | 3.104 | 4.350 | 4.591 |
| 256 | Anchor | 2.463 | 2.464 | 2.466 | 2.466 | 2.466 |
| 256 | Projection only | 2.513 | 2.580 | 2.800 | 2.961 | 2.979 |
| 256 | Normalize only | 2.486 | 2.476 | 3.006 | 4.337 | 4.682 |

At 256 bytes, loss rose by 0.002 nats from four to 128 passes with the
learned anchor. The increase was 0.400 with the matched projection control
and 2.206 with normalization alone. This ordering of increases held for
each seed. Depth beyond training did not improve mean loss. The anchor
had a smaller advantage at four passes and lost to both controls on seed 1.
Its 0.012-nat mean advantage over normalization at four passes is small
compared with the seed variation. These results support keeping the anchor
as a stability option in a separate language experiment. They do not justify
spending 128 passes per token or changing an active training recipe.

[Individual text runs and training input hashes](results/fern_probe/transfer_text.json)

## Reproduce

Start from the environments in the [pilot instructions](fern_probe.md#reproduce).
The graph runs use NumPy 2.4.6. The text runs use PyTorch 2.7.1+cpu and
the upstream FERN source at `b67a88f85124f7d2ffed0cd86a7c0386976c23ac`.
Set FERN to that checkout and TORCH_PYTHON to the interpreter with PyTorch.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
out=build/fern-transfer-reproduction
mkdir -p "$out"
python -m pytest -n0 -q tests/test_fern_transfer.py tests/test_fern_probe.py tests/test_step_loops.py tests/test_hybrid_step_loops.py
for seed in 0 1 2; do
    python -m triadic.fern_transfer train "$out" --seed "$seed"
    python -m triadic.fern_transfer evaluate "$out" --seed "$seed"
    "$TORCH_PYTHON" scripts/research/fern_transfer_text.py "$FERN" "$out/text$seed.jsonl" --seed "$seed"
done
python scripts/research/fern_transfer_report.py "$out" "$out/summary"
```
