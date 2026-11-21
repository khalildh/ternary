# Hierarchical Diffusion Transformer in integers

**Status: provisional.** Measured only at toy scale: 16×16 synthetic images, D 32, 3000 steps, 3 seeds, on a
4-core x86-64 CPU. The paper's claims (ImageNet 256, FID) are not tested here.

`examples/hit_int.tern` implements HiT from Wu, Wang, Guo, Wei, Kavraki, Mireshghallah and Wu, *Hierarchical
Diffusion Transformer for End-to-End Image Generation* (arXiv:2611.22962, 2026). It is a pixel-space diffusion
transformer with ternary weights, trained with integers only. `hit/intref.py` is its numpy spec, and the program
matches it bit for bit, interpreted and compiled (`tests/test_hit.py`).

```sh
uv run python -m tern.compiler examples/hit_int.tern --run -- steps=3000 every=500 neval=8 pred=1 mode=1 ppm=1
uv run python -m hit.intref steps=200 every=50 mode=1          # the spec (slower)
uv run --with jax python -m hit.gradcheck                      # the grouping backward against autodiff
uv run python -m tern examples/hit_summary.tern dir=runs/hit/main seeds=3
```

## The architecture

HiT's idea: let the generator learn a visual hierarchy instead of keeping one token per patch through the whole
network. After the first transformer blocks, related tokens are *grouped*. The deeper blocks process one token per
group, and *ungrouping* puts the result back at the token positions.

    patches -> NE encoder blocks -> group -> NM middle blocks on [class, time, groups] -> ungroup + skip -> ND decoder blocks -> head

- **Affinity.** Two ternary projections of the token features, each row normalized to unit length, give
  `S = ½(qᵢ·kⱼ + qⱼ·kᵢ)` (paper eq. 2).
- **Hard groups.** Average-linkage agglomerative clustering repeatedly merges the two clusters with the highest
  mean affinity. Merges whose mean affinity is at least τ are kept. Groups need not be connected in the image.
- **Soft weights.** Each token's mean affinity to each hard group goes through a softmax with temperature `T_r`,
  giving `A` (N × K, rows sum to 1). Pooling: `Z = Pᵀ H` with `P` the column-normalized `A`. Ungrouping:
  `H̃ = A·M(Z) + H·Wᵀ`, the skip `W` initialized to the identity (eq. 3). Gradients reach the projections through
  `A`, not through the hard partition.
- **Compression loss.** The H-Net ratio loss `1 + (f_h − ρ)(f_s − ρ)/(ρ(1 − ρ))`, where `f_h` is the actual
  retained fraction and `f_s` a soft one: each merge of the full tree replaced by `σ((s_m − τ)/T_b)` (eqs. 4, 11).
  τ is calibrated once, before training, to the target ratio r on noised training batches (A.3).
- **Diffusion** as in JiT: `x_t = t·x + (1 − t)·ε`, loss `MSE / max(1 − t, 0.05)²` (the velocity loss), Euler
  sampling. **Conditioning** by tokens only: a class token and a time token, no adaLN (A.4). They bypass grouping.

`mode=` selects the middle: `0` no grouping (every block at full resolution, the JiT-like baseline), `1` HiT's learned
grouping, `2` a fixed grid grouping (r consecutive tokens in raster order per group: the same compression, no
learning). Modes 0 and 2 run the same blocks; mode 1 adds the two affinity projections.

## In integers

There are no floats in the program. Every matrix is ternary (packed `ptrit`) and trained by the trit update; the
blocks, the norm (q8r: per-row power-of-two shift to int8), FiLM gains, the integer softmax and the `(int64,
exponent)` gradient pairs are `examples/lol_int.tern`'s (docs/lol.md), with bidirectional attention and a key mask
for the padded group slots.

| piece | integers |
|---|---|
| affinity | `a = q8r(H)`; `q = a W_qᵀ`; `qn = round(q·2⁷ / isqrt(q·q))`; `S = qn knᵀ + kn qnᵀ` (Q15 cosines, exact) |
| merge tree | means `floor(Σ_{U×V} S · 2⁸ / (\|U\|\|V\|))` (Q23), ties to the first pair in row-major order; merge = row and column a += row and column b of the (symmetric) sum matrix |
| hard groups | the prefix of merges with height ≥ τ (heights never increase); a group is labelled by its smallest token |
| soft weights | `e = floor(S·Mem / \|G\|)`, `A = isoftmax(e ≪ (TR + 1))` (Q15), `T_r = 2^-TR` |
| pool / ungroup | `Z = round(Aᵀ H / ΣA)`, `R = rshr(A·M(Z), 15)`, skip `(q8r(H) W_skᵀ) ≪ k` |
| merge sigmoids | `σ(rshr(s − τ, 7 − TB))` from `iexp` (Q16 in, Q15 out), `T_b = 2^-TB` |
| noise | Irwin–Hall: 4 uniforms from `rand32`, scaled to std 64 (pixels are ±64) |
| time | `t = j / NT`, `j` in 0..NT−1; loss weight `NT² / (NT − j)²` (Q8); Euler `x += round((x̂ − x)/(NT − j))` |

The backward of the grouping is new code: softmax, pooling and ungrouping, the normalization
(`dq = (2¹⁴ dqn − qn (qn·dqn)) / (2⁷ ‖q‖)`), the symmetric affinity, and the compression loss in the same loss units
as the diffusion loss (scaled by `B·P·2048`, P the pixels per image). `hit/gradcheck.py` builds the float twin with
the integer pass's partition, merge tree and shifts, and compares with JAX autodiff: cosine ≥ 0.9998 and norm ratio
within 0.3 % for both projections, the skip and H, for the soft-weight path and the compression path separately.

**Departures from the paper.**

- One grouping stage (the paper uses two 2× stages), on a 16×16 image of 8×8 patches of 2×2 pixels.
- Two grouping projections of width DG = 16, ternary, after a power-of-two norm (q8r) instead of a learned norm.
- ReLU FFN, power-of-two max norm, learned trit position table instead of SwiGLU, RMSNorm, RoPE.
- Time levels on a grid of NT = 16, uniform (JiT samples t from a logit-normal).
- The trit update instead of AdamW, no EMA of weights, no group guidance, no CFG.
- **`pred=1`, velocity prediction**: `x̂ = x_t + (1 − t)·F`, same loss. With the network predicting x directly
  (`pred=0`, JiT and HiT), the 1/(1−t)² weight is dominated by nearly clean inputs, where an int8 / ternary network
  must reproduce `x_t` almost exactly. At 1000 steps (mode 0, seed 1) x-prediction reached val loss 2.6–2.9, worse
  than the per-level linear shrink of the input (1.57). Velocity prediction reached 1.06 at 500 steps. All the runs
  below use `pred=1`.
- Synthetic data (below), not ImageNet.

## The data

Each 16×16 RGB image has a background of one of six palette colours (±64 per channel) and two objects of one class
(square, disc, triangle, cross) in other palette colours, at random positions and sizes (radius 2–5). The class is
the conditioning. Each patch's label (background, object 1, object 2: the most frequent pixel label) gives the
grouping **purity**: the share of tokens whose group's majority label is theirs. Sample quality is measured by the
**palette distance**: the mean, over the pixels of 16 samples (four per class), of the squared distance to the
nearest palette colour, per channel (0 for real images).

## Results

RESULTS

## Files

- `examples/hit_int.tern`: the program (keys in its header). `ppm=1` writes the samples (`hit_samples.ppm`) and,
  for the grouping modes, the validation images, their noised inputs and the groups (`hit_groups.ppm`).
- `hit/intref.py`: the numpy spec, the same lines bit for bit (`python -m hit.intref key=value ...`).
- `hit/gradcheck.py`: the float twin of the grouping and the autodiff check.
- `examples/hit_summary.tern`: the table from the run logs.
- `hit/results/`: the logs and pictures behind the results.
- `tests/test_hit.py`: tern against the spec in four configurations, compiled against interpreted, the merge tree
  against a reference average linkage, the grouping's invariants, calibration, the data, the autodiff check.
