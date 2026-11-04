# Library of Layers in integers

`examples/lol_int.tern` implements Library of Layers (LoL) from Rahmani, McLeish, Li, Lotfi, Frossard and Goldblum,
*Library of Layers: adaptively ordering transformer layers at runtime* (arXiv:2611.03526, 2026). It is a ternary
transformer trained with integers only. `lol/intref.py` is its numpy spec; the program matches it bit for bit,
interpreted and compiled (`tests/test_lol.py`).

```sh
uv run python -m tern examples/lol_int.tern steps=300 every=100            # interpreter (~0.6 s a step)
uv run python -m tern.compiler examples/lol_int.tern --run -- steps=3000 every=500 neval=4 seed=1   # ~0.2 s a step (x86)
uv run python -m lol.intref steps=300 every=100                            # the spec (slower)
uv run --with jax python -m lol.gradcheck                                  # the backward against autodiff
```

## The architecture

A standard transformer runs its layers in a fixed order. In LoL, a router chooses the next block at runtime from a
shared library:

- **prelude, core, coda.** `NP` prelude blocks and `NC` coda blocks use full causal attention. Between them, a
  routed core runs `DEPTH` steps. Each step applies one block from a library of `LIB` blocks that every depth
  shares. A block can run at several depths or not at all, so one knob spans the regimes: `LIB=1` is a looped
  transformer (one block reused), and a library larger than the depth is sparse, like a mixture of experts.
- **strided windows.** At routed depth `d` the sequence is cut into windows of `W` tokens. The boundaries shift by
  `δ_d = (d·S) mod W`, so information crosses window edges as depth grows. All tokens of a window use the same
  block, and the block's attention is causal *within the window only*. Queries and keys therefore always come from
  the same block's projections, which avoids the Q–K mismatch the paper describes for per-token routing.
- **the router.** Window `k > 0` is routed on the mean, over the earlier windows `j < k`, of each window's mean
  hidden state. The choice uses nothing from the window itself or later, so it stays causal. Window 0 is routed
  on the mean of a learned per-depth vector `e_d` and the first token's state.
- **top-1 routing with a gradient.** The window moves by `s ← s + α·(block(s) − s)`, where α is the router's
  probability of the chosen block. The loss reaches the router only through α, as in MoE routing.
- **loss-free load balancing** (Wang et al. 2024). A per-expert bias is added to the probabilities for the choice
  only. After every step it moves by `brate·sign(mean load − load)`.
- **noise** on the router logits while training (the paper follows Shazeer et al.). It is integer noise with a
  triangular distribution of width `noise`.
- **FiLM.** A learned scale and bias per depth after each norm: `γ_d ⊙ norm(x) + β_d`. The library blocks
  themselves are depth-free.
- **growing.** With `grow=G`, the core starts 1 deep and reaches `DEPTH` after G steps. The paper's schedule is
  1 − sqrt; this one is linear.
- **path forcing.** `force` replaces the router's choices with a fixed path, one expert per depth.

## In integers

There are no floats in the program. Every weight matrix is ternary (packed `ptrit` trits): the embedding, the
positions, the unembedding, every block's q, k, v, o and two FFN matrices, and the routers. All of them are trained
by the latent-free trit update (`examples/trit_update.tern`) on their gradient, fitted to 30 bits.

| piece | integers |
|---|---|
| product inputs | `q8r`: per row, shift by `k = max(0, bitlen(max|x|) − 7)` and clamp to int8 |
| FiLM | `clamp(rshr(a·γ + (β ≪ 6), 6), −127, 127)`, γ in Q6 |
| attention | scores `(q·k) ≪ AS` as Q16 logits, the integer softmax (`iexp`, Q15), `o = rshr(P v, 15)` |
| block | `Δ = o Woᵀ + q8r(relu(film(h1) W1ᵀ)) W2ᵀ`, with `h1 = x + o Woᵀ`; ReLU, not the paper's SwiGLU |
| window update | `s += rshr(α·Δ, 15)`, α the router's Q15 probability |
| router | `z = q8r(r) R_dᵀ`, probabilities `isoftmax(z ≪ RZ)`, choice `argmax(A + bias)` |
| head | `z = film(s) Woutᵀ`, `p = softmax((z − max) ≪ ZS)` in Q24, error `p − onehot` |
| γ, β, e_d | `P ← P − fit(G, gstep)` (the largest change about 2^gstep; `estep` for e_d) |

**Gradients** are pairs `(g, e)`, an int64 tensor and an exponent, with value `g·2⁻ᵉ`. A fixed-point factor (a Q15
probability, a q8r shift, a Q-format) changes only the exponent. `fit` rescales a tensor exactly, by a power of
two, to a bit budget. `gadd` aligns two exponents before adding. The power-of-two norm is differentiated
almost everywhere: its shift is locally constant, so `∂ rshr(x, k)/∂x = 2⁻ᵏ`. Across rows, the rows are aligned to
the smallest shift.

`lol/gradcheck.py` builds the float twin of a forward pass: the same weights, windows and router choices, each
q8r a multiplication by the integer pass's `2⁻ᵏ`, and float softmaxes. It compares the integer backward with
JAX's autodiff of the twin. Every parameter's gradient has cosine ≥ 0.99 with the float one (`test_backward_matches_autodiff`,
which skips without JAX).

**Departures from the paper.**

- The router's input is a stop-gradient: α trains the router weights and `e_d`, but not the hidden states that
  feed the router.
- The FFN is ReLU, not SwiGLU.
- The norm is a power-of-two max norm, not RMSNorm.
- Positions are a learned trit table, not RoPE.
- The router logits get uniform-sum noise, not Gaussian noise.
- The optimizer is the trit update, not Muon/AdamW.
- The paper's experiments are 360M–1B models on text; this is a small model on a synthetic task.

## The task and the results

The task has four ops: `[OP a₁..aₙ SEP b₁..bₙ]` with `b = op(a)` for op ∈ {copy, reverse, add1 (mod M), rotate
left}. The digits are 0..7 (M = 8) and n = 7, so T = 15. The loss is on the b's. This mirrors the paper's
maze/sudoku setup, where the algorithm is named in the prompt and the outputs share one syntax.

The defaults are D 32, 4 heads, F 64, 1 prelude block, routed depth 4, library 4, 1 coda block, W 8, S 4, B 32,
ZS 9, RZ 8, η 20000, γ 100. The table shows 3000 steps (`lol/results/*.log`). The train column is accuracy on answer
tokens, a running mean over steps 2501–3000; eval is 128 held-out sequences at step 3000.

| core | parameters in the core | train | eval |
|---|---|---|---|
| LoL, library 4 (seeds 1, 2) | 4 blocks | 0.861, 0.840 | 0.928, 0.800 |
| LoL, library 8 | 8 blocks (4 active) | **0.925** | 0.943 |
| LoL, library 4, `grow=1000` | 4 blocks | 0.895 | **0.964** |
| fixed stack, `fixed=1` (seeds 1, 2) | 4 blocks, block d at depth d, α = 1 | 0.452, 0.461 | 0.449, 0.508 |
| looped, `LIB=1` (seeds 1, 2) | 1 block, run 4 times | 0.485, 0.371 | 0.436, 0.353 |

**The gap is α's damping, not routing.** The table above makes routing look worth 2× over a plain stack, but the
plain stack also applies every window's update in full (α = 1), while the router scales it by its probability
(often 0.3–0.7). The ablation (`lol/results/ablation/`, eval on 1024 sequences) gives the fixed stack a constant α
(`falpha=`, Q15):

| fixed stack | train | eval |
|---|---|---|
| α = 1, η 10000 / 40000 (seed 1) | 0.579 / 0.429 | 0.582 / 0.503 |
| α = 1, ZS 8 / 10 (seed 1) | 0.550 / 0.642 | 0.616 / 0.677 |
| **α = 0.5** (`falpha=16384`, seeds 1, 2, 3) | **0.910, 0.914, 0.911** | 0.888, 0.933, 0.898 |
| α = 0.25 (`falpha=8192`, seed 1) | 0.831 | 0.838 |

With its updates halved, the plain stack of the same four blocks matches or beats the routed core (0.84–0.86 at
library 4). Retuning the rate or the logit scale does not substitute for it. So with the integer trit update,
damping each block's residual update matters a lot. Routing itself buys no accuracy on this task, which matches
the paper's claim (LoL competitive with dense models), not more. Library 8 and growing (0.925, 0.895) have not
been compared with a damped stack. The ablation's LoL reruns on the larger eval set stopped early, at step 2000
(`seed_*.log`: 0.817, 0.777, 0.522 train), when the container restarted.

**Paths and forcing.** The report gives, per op, the mode path (the expert the last window used at each depth) and
its share. It then forces each op's mode path on every window of every prompt. For each prompt op it prints the
answer accuracy against the prompt's own op (`own`) and against the forced path's op (`follows`), in ‰. Two
examples:

- At 1500 steps (`sweep_ZS_8_eta_20000_steps_1500.log`), the ops took distinct paths: copy [3,3,3,3], add1
  [1,1,1,1], reverse [0,2,0,0], rotate [2,0,0,0]. Forcing copy's path made add1 prompts output the copy (838‰),
  and forcing add1's path made copy prompts output add1 (767‰).
- At 3000 steps, library 4, seed 2: forcing copy's path turns reverse prompts into copies (696‰) and add1 prompts
  too (751‰).

So the path carries the algorithm and can be steered, as in the paper's Figure 3. It does so less cleanly than
there:

- The mode paths' shares are 13–73 % (the paper's are near 100 %).
- Forcing does not move every op: rotate is the hardest to switch.
- The library-8 run's paths are more spread out.

## Files

- `examples/lol_int.tern`: the program. It takes `key=value` arguments (listed in its header) and prints step
  lines and the report.
- `lol/intref.py`: the numpy spec, the same lines bit for bit (`python -m lol.intref key=value ...`).
- `lol/gradcheck.py`: the float twin and the autodiff check.
- `lol/results/`: the logs behind the table.
- `tests/test_lol.py`: tern against the spec for four configurations (routed; growing with no prelude; looped;
  fixed), compiled against interpreted, windows, forcing, balancing, the task, and the autodiff check.
