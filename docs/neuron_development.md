# Neuron development and weak activations

Two measurements from Goodfire's essay "Neural Networks Are Already Clean" (Cammarata 2026,
<https://already-clean.goodfire.com/>), made testable on the integer models of this repo: the integer transformer
(`.npz`) and the integer hybrid (`RUN/step_NNNNN`). Both run on the exact integer references the chat inspector
traces (`chat/patching.py`'s hookable forwards), so every number is the served model's.

## Recursive generalization: one unit over training (`chat/develop.py`)

The essay's claim: apparent polysemanticity mostly comes from units growing outward over training into related
territory ("iy" -> "diy" -> "do it yourself"). You see it by following one unit across checkpoints.

- **Checkpoints**: a hybrid run's `RUN/step_NNNNN` directories (the trainer saves one every 10%), or several `.npz`
  exports of one integer model (a list, or the `.npz` files of the same shape next to one).
- **Unit**: the integer transformer's MLP hidden unit `SiLU(gate) * up` (Q16); the hybrid's triadic code unit `x_i`
  / `y_i` (index `F + i`), measured as the code times its half's scale, `rshr(c8 * ac, 16)` = Q16 of `p_i / |p_half|`.
  (A code alone is its projection over the half's max: every token has a `+-CQ` code in each half, so the top of
  `c8` is all ties.) Both are signed: both poles are followed.
- **Identity across steps**: a unit keeps its index. The hybrid trainer updates fixed tensors weight by weight
  (`docs/integer_hybrid.md`): it never permutes, resamples or reinitializes code units. Checkpoints of different runs
  (a merge of unaligned runs) would break this.
- **Per step** (all checkpoints, or every K-th and the last): both poles' top-k contexts; max, min and the firing
  rate (|a| >= 10% of the step's max |a|); drift against the step before: the overlap of the top-k (window, position)
  sets and the Pearson correlation of the activations over all tokens (1 for identical checkpoints).
- **Facets**: the union of every step's top contexts, clustered greedily in step order by the tokens around the max
  (the token there, weight 1; the two before, 0.5 and 0.25; the one after, 0.25; cosine >= 0.5 to a facet's centroid
  joins it), at most 8 (the rest "other"). Each step's share of the top-k per facet sums to 1: the essay's grey bands.
- **find**: a layer's units ranked by how much they broaden: the entropy (bits) of their facet shares at the last
  checkpoint minus the first (clustered per unit and pole over those two steps' top contexts).

```sh
uv run python -m chat.develop build --run runs/hyb --text story.txt          # cache every step and layer once
uv run python -m chat.develop --run runs/hyb --layer 3 --unit x17 --text story.txt [--every 2]
uv run python -m chat.develop find --run runs/hyb --layer 3 --text story.txt
uv run python -m chat.develop --run a.npz b.npz c.npz --layer 1 --unit 40 --corpus tinystories
```

Windows: `--windows 32` of `--len 64` tokens (`--text` consecutive, `--corpus` random from `valid.bin`). The
activations are cached per window set as `RUN/develop/<key>/<step>.L<l>.npz` (the units' integers, tokens x units);
`RUN/develop/latest` names the last set built, which the chat server uses. In the inspector: the **Over training**
card of the Activations tab (docs/chat.md).

## Weak activations matter little (`chat/weak.py`)

The essay: keeping only each layer's strongest activations (zeroing the weakest p%) barely changes accuracy (the
weakest 75% cost about one point), and what changes are near-ties between related answers; removing the strongest 7%
is catastrophic.

- The site: the FFN's hidden units (int: `g` before `mlp_subln`; hybrid: the codes `c8` before the pair products,
  ranked by their scaled strength). A hook sees each layer's activations as they arrive, after any ablation upstream.
- **layer** mode zeroes the weakest p% of a layer's |activations| (all units x all positions of the context, by
  rank; p = 100 is the FFN block ablated, exactly `chat/patching.py`'s zero ablation); **unit** mode zeroes, per unit,
  the activations below p% of its max |activation| over the context.
- The control removes the strongest activations of the same total |activation| mass, per layer and context.
- Reported for p in 25, 50, 75, 90, 95, 99 at one layer or all at once: next-token loss, accuracy, KL from the
  unablated model, the share of activations and of the mass removed; and at one p the flips: the positions whose
  top-1 changes, with the old and new tokens and whether the base top-2 margin was below a threshold (1 nat: a
  near-tie), against the share of near-ties among all positions.

```sh
uv run python -m chat.weak --model runs/hyb/step_02000 --text story.txt [--mode unit] [--layers 3]
```

In the inspector: the **Weak activations** card of the Interventions tab; `POST /api/patch/weak`.

Tests: `tests/test_develop.py` (activations equal a direct trace of each checkpoint, drift 1 for identical ones, facet
shares sum to 1, find ranks a planted broadening unit first, the endpoints, the CLI) and `tests/test_weak.py` (the hook
is the reference bit for bit, p = 0 is the identity, p = 100 at a layer is the FFN ablation, the masks, the curves on
a toy, the flips on a constructed near-tie, the endpoint).
