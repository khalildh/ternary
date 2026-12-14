# Testing FERN's recurrent anchor in Tern

See the [larger graph and byte-model follow-up](fern_transfer.md) for changing memory and a matched projection control.
These are separate CPU experiments. Neither modifies the weights of a deployed
or actively training model. Tern checkout `330bfd37d57449a43de50916d43634818716aee1`
and [FERN checkout b67a88f](https://github.com/kongtou20070406/FERN-Looped-LM/tree/b67a88f85124f7d2ffed0cd86a7c0386976c23ac)
are the starting points.

## Integer graph transitions

The [existing 16-node toy](step_supervised_loops.md) gives a query and an
immutable table of successors. The model must follow one edge per recurrent
pass. Every example has a fresh random permutation forming one cycle.
All six training runs use seeds 0, 1 and 2 in matched pairs, 2,000 optimizer
updates, eight graphs per update, four supervised steps, and the existing
integer optimizer for shared weights. All three pairs use the same 512 held-out
graphs. The evaluator checks for exact graph/start overlap with training.

The experimental transition between consecutive passes is

    next = start + W @ (h / ||h||₂)

Here start is a one-hot query embedding with unit length, so the ratio of RMS
norms in FERN reduces to inverse L2 length. Each step predicts from h before
the transition. The input to the first pass is unchanged. W adds 1,024 Q16
weights initialized to 0.35 times identity. Its update uses integer momentum
SGD, momentum 7/8 and learning rate 1/32, with elementwise limits of ±2.
Gradients pass through normalization with straight-through rounding.
Integer square root and division introduce rounding. Memory rows stay fixed,
so this test does not introduce a duplicate attention bank or its logit bias.

Controls on the original checkpoint include unmodified recurrence, resetting
to the predicted node embedding every eight steps, a fixed 0.35 anchor and
rescaling the query to unit length without reinjecting the starting node.
A final control removes the learned anchor at evaluation. The main metric is
the fraction of **entire trajectories** correct through each depth. Final-node
accuracy alone can be misleading because every 16 steps a correct walk returns
to the starting node. At 128 steps the example still has 16 nodes.

### Complete trajectories

All three baseline parameter hashes match Tern's archived training runs.
Each cell counts seed/graph pairs with every step correct out of 1,536.
The same 512 graphs were used for each seed.

| Transition | 4 | 32 | 50 | 128 |
| --- | ---: | ---: | ---: | ---: |
| Original | 1,536 | 1,285 | 580 | 72 |
| Predicted reset every eight steps | 1,536 | 1,536 | 1,536 | 1,536 |
| Fixed anchor on original weights | 0 | 0 | 0 | 0 |
| Normalize only on original weights | 1,536 | 1,536 | 1,536 | 1,536 |
| Jointly trained anchor | 0 | 0 | 0 | 0 |
| Remove anchor from jointly trained model | 0 | 0 | 0 | 0 |

The learned anchor got all first steps right, then only 186 of 1,536 second
steps. This one optimizer setting failed to learn the task. A likely issue
is that the start node keeps competing with the changing query. The graph
table already supplies fixed evidence. The result leaves open whether an
alternative optimizer, scale or representation could learn a useful anchor.

The original mean output RMS rose from 0.234 at step four to 4.448 at 128.
Normalization alone held it near 0.219 at both depths. On a follow-up with
128 fresh graphs per seed, both normalization alone and the eight-step reset
completed all 384 trajectories through 1,000 steps. Unmodified recurrence
completed zero. We stopped a condition early when every graph had already
made an error. This checks repeated execution on small cycles. It does not
demonstrate a thousand distinct reasoning operations or novel graph sizes.
Normalization keeps the continuous state and requires no argmax feedback.
It tied the existing reset control on this task.

[Per-seed results and training curves](results/fern_probe/graph.json) ·
[1,000-step follow-up](results/fern_probe/stress.json)

## Separate language-model check

The upstream PyTorch model uses two recurrent layers, one prelude and one
coda layer, width 64, four query heads, two KV heads, a 16-position live
window and balanced dual-bank attention. Compare its native learned anchor
(`reset_wh`) with the upstream norm-only recurrence (`cum_norm`). Both use
the same seed and data order. Their parameter counts differ because the
norm-only version drops the learned matrix.

Each run trains from scratch for 256 AdamW updates, four 64-byte inputs per
update, cycling through depths 1–4. Training samples come from
`docs/integer_hybrid.md`. Evaluation uses the first 4,096 bytes of
`docs/long_context.md`, split into blocks of 64 or 256 bytes, with the
last byte used only as a target. Report mean next-byte cross-entropy in nats.
The two documents cover similar topics. This is a small FP32 test of the
original code, without a dense baseline, and cannot predict production
language quality, throughput or million-token recall.

### Mean next-byte loss across three seeds

Lower is better. Depth counts recurrent passes over the same input.

| Input bytes | Mode | 1 | 4 | 16 | 64 | 128 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 63 | Learned anchor | 2.623 | 2.635 | 2.636 | 2.636 | 2.636 |
| 63 | Normalize only | 2.663 | 2.664 | 3.225 | 4.364 | 4.536 |
| 255 | Learned anchor | 2.631 | 2.642 | 2.643 | 2.643 | 2.643 |
| 255 | Normalize only | 2.663 | 2.655 | 3.149 | 4.317 | 4.526 |

The learned anchor stabilized loss beyond training depth on all three seeds.
Increasing depth did not improve mean language quality. At four passes on
255-byte inputs the difference was small and seed 1 favored normalization
alone. The learned model has 156,744 parameters versus 152,584 for the
control. [Individual runs](results/fern_probe/text.json)

## Recommendation

Keep the current training recipe. For the graph actor, test norm-only
feedback on larger graphs and tasks with changing memory. For language,
test a learned anchor in a separate recurrent model at matched compute and
measure held-out loss before using extra passes. These pilots give no basis
for adding an anchor to an existing non-recurrent checkpoint.

## Reproduce

Run from the Tern root with NumPy 2.4.6. The second part uses a separate
environment with PyTorch 2.7.1+cpu and the external FERN checkout.

```sh
out=build/fern-reproduction
mkdir -p "$out"
python -m pytest -n0 -q tests/test_fern_probe.py tests/test_hybrid_step_loops.py tests/test_step_loops.py
for seed in 0 1 2; do
    python -m triadic.step_loops_run --variant block-trace --steps 2000 --seed "$seed" --out "$out/base$seed.json"
    python -m triadic.fern_probe train "$out" --seed "$seed"
    python -m triadic.fern_probe evaluate "$out" --seed "$seed"
done
python -m triadic.fern_probe stress "$out"
# Set FERN to the pinned upstream checkout.
OMP_NUM_THREADS=1 python -m pytest -q "$FERN/tests/test_fern_invariants.py"
OMP_NUM_THREADS=1 python scripts/research/fern_text_probe.py "$FERN" "$out/text.jsonl"
```
