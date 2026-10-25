# Fully linear attention from the repo's primitives

**Status: small / synthetic.** Tiny models (64-128 wide, 1-4 layers) on a 4-core x86 container with JAX on the
CPU; one or two seeds per cell. The integer layer in tern is checked bit for bit.

Softmax attention compares every token with every earlier one: O(T²) work, and a KV cache that grows with the
context. Drop the softmax and `(Q Kᵀ) V = Q (Kᵀ V)`. `Kᵀ V` is a fixed dk x dv matrix, written one outer product
`k vᵀ` per token: O(T) work and a constant state (Schmidhuber's 1991 fast-weight programmer, the "unnormalized
linear Transformer"). The catch is capacity: a dk-wide state holds about dk clean associations. This doc builds the
best fully linear mixer it could from the repo's own pieces: sparse ternary codes, the triadic memory's outer-product
keys, the delta rule, the trit update's additions-only writes. No softmax anywhere, no attention layer kept.

Code: `linear/mixers.py` (the mixers, the exact parallel training form and the token-by-token loop),
`linear/mqar.py` (associative recall), `linear/lm.py` (TinyStories LM), `linear/intref.py` (the integer spec),
`examples/linear_attn_int.tern` (the integer layer in tern), `tests/test_linear_attn.py`, `linear/results/` (every
run's log), `linear/jobs_*.txt` (the runs, `sh linear/run.sh linear/jobs_X.txt [module]`).

## The mixers

Per head a state S (dk x dv), the same work per token at any context length:

| mixer | update | read |
|---|---|---|
| `fwp` (1991) | S += k vᵀ | o = Sᵀq |
| `delta` (DeltaNet) | S += β k (v − Sᵀk)ᵀ | o = Sᵀq |
| `gdn` (Gated DeltaNet) | S = α (I − β k kᵀ) S + β k vᵀ; causal conv (width 4) on q, k, v; o = RMSNorm(o) ⊙ SiLU(x W_g) | o = Sᵀq |
| `tgdn` (this doc) | `gdn` with **triadic keys**: k = kx ⊗ ky, q = qx ⊗ qy, dk = dt² | o = Sᵀq |

q and k are unit vectors (`--tern`: threshold-ternary codes, |x| > rms(x), straight-through, blended in over the
first 30% of training, as in triadic/reason.py). `--vbits 2`: ternary values (absmean). Training uses the exact
parallel form (README section 3's kernel form with the gate: S starts empty, so the writes solve one triangular
system); `recurrent` is the decode loop and equals it to 1e-14.

**The recipe.** One layer, two settings of its key:

1. **The delta rule** (write only the error of the current read).
2. **A decay gate α**: `--gate-init slow` (α in [0.99, 0.9999]) for recall (the LM runs used Mamba-2's init).
3. **A causal convolution** (width 4) on q, k, v, with SiLU on v only (not on q, k: below).
4. **RMSNorm and a SiLU output gate**, with W_g initialized at std 1/sqrt(D) (not 0.02: below).
5. **Ternary q, k codes** (`--tern`). Their cost on language is small (0.09 nats), and they make the update
   additions of rows.
6. The key, by the job:
   - **language** (`gdn`): a plain 32-wide ternary key. Best LM here: 2.652 with ternary keys, 2.56 float, against
     2.71 for softmax attention.
   - **in-context recall** (`tgdn --dt 16`): **triadic keys from two sparse ternary codes**, k = kx ⊗ ky. Two 16-wide
     codes give a 256-wide key with a few nonzeros: capacity (the key width) grows as dt² while the projections grow
     as 2 dt. Best recall here: 0.95 at 256 pairs, against 0.42 for any 32-wide linear state and 0.12 for the repo's
     earlier triadic cube.

Ternary values (`--vbits 2`) make the whole state update integer, but cost 0.08 recall and 0.4 nats on language.
With ternary q, k the state update is already additions plus per-token scalars (α, β, 1/sqrt(n)); the tern layer
below is that, in integers.

## Associative recall (MQAR)

Fused MQAR (triadic/mqar.py's task: each pair at one position, then 16 of the keys again; 512 keys, 128 values),
one layer, dim 64, 2 heads, curriculum 8..256 pairs, 6000 steps x 32, lr 1e-3, the setup of triadic/README.md
section 32. Recall at 256 pairs, and the numbers each head stores:

| mixer | state per head | recall at 64 / 128 / 256 pairs |
|---|---|---|
| softmax attention | 17,408 (2 dh T) | 1.000 / 1.000 / **1.000** |
| fwp (1991), dk 32 | 1,024 | 0.830 / 0.503 / 0.252 |
| delta, dk 32 | 1,024 | 0.961 / 0.753 / 0.416 |
| gdn, dk 32 | 1,024 | 0.785 / 0.445 / 0.218 |
| gdn, dk 32, ternary codes | 1,024 | 0.717 / 0.393 / 0.184 |
| gdn, dense dk 256 | 8,192 | 0.853 / 0.512 / 0.197 |
| gdn, dense dk 256, ternary codes | 8,192 | 0.885 / 0.571 / 0.282 |
| tgdn, dt 16, float codes | 8,192 | did not learn (chance after 2.5k steps; stopped) |
| **tgdn, dt 16, ternary codes, slow gate** (seeds 0, 1) | 8,192 | 1.000 / 0.998 / **0.953**; 1.000 / 0.999 / **0.955** |
| tgdn, dt 16, ternary codes, Mamba gate init (seed 1; seed 0 sat at chance to step 1.5k, stopped) | 8,192 | 1.000 / 0.998 / 0.958 |
| tgdn, dt 16, ternary codes, no gate (seeds 0, 1) | 8,192 | 1.000 / 0.997 / 0.950; 0.717 / 0.550 / 0.380 |
| tgdn, dt 16, ternary q, k **and v**, slow gate | 8,192 | 1.000 / 0.983 / 0.870 (**the same through the integer state update**) |
| tgdn, dt 16, ternary codes, SiLU on q, k | 8,192 | 0.999 / 0.979 / 0.833 |
| triadic/README.md section 32: tripos, one cube | 8,192 | 0.553 / 0.265 / 0.122 |

- **The triadic ternary key is the lever.** At the same 8,192 numbers per head it recalls 0.95 at 256 pairs where
  a dense 256-wide key recalls 0.20-0.28, and the repo's earlier triadic cube 0.12. It is a 3x improvement over the
  best 1,024-number linear state (delta, 0.42) for 8x the state, and still short of attention (1.000) at about half
  attention's numbers at T = 272. Attention's cache grows with T; this state does not.
- **Ternary codes make the triadic key trainable.** With float codes the same layer never left chance. Ternary codes
  do not help the dense keys much (0.20 → 0.28).
- **The gate costs recall at small key width** (gdn 0.22 vs delta 0.42 at dk 32). With triadic keys the slow-init
  gate is the reliable choice: 0.953 / 0.955 on two seeds, where the ungated layer gave 0.950 / 0.380. The full gated
  layer (gate, convolution, output gate) also wins on language (below).
- **Ternary values cost 0.08** (0.953 → 0.870), and with them the whole state update is integer: recall read
  through linear/intref.py's integer core equals the float recall at every size (`--int-eval`).
- **Runs stall, then break through.** Gated runs sometimes sit at chance for 1-2k steps (the slow-gate seed 0 run
  did, then reached 0.953). One run per cell can mislead: two seeds above, more are needed.

**Ablations that set the recipe** (fused MQAR, 32 pairs, 2000 steps, `abl_*`, `smoke_*`):

| change | recall |
|---|---|
| gdn as first written (SiLU on q, k; W_g at std 0.02) | 0.031 |
| W_g at std 1/sqrt(D), SiLU on q, k | 0.009 |
| W_g at std 1/sqrt(D), no SiLU on q, k | 0.760 |
| delta, fwp, attention (same budget) | 0.994, 0.995, 1.000 |

SiLU on q and k (Gated DeltaNet's choice) makes every key non-negative; dense non-negative unit keys overlap, which
an associative memory cannot afford. The single-part ablations of the first gdn (no gate 0.995, no conv 0.890, no
output gate 0.993, gate only 0.987; all with the old W_g init and SiLU on q, k) show that no single part was broken.

## Language modelling (TinyStories)

4 layers, dim 128, 4 heads, SwiGLU MLPs, tied embedding, seq 256, batch 16, 1500 steps (6.1M tokens), AdamW
lr 3e-3 with a cosine schedule. Data: the first 60 MB of TinyStoriesV2 with a 4096-token BPE (data/ts_small, made by
`python -m linear.prep_data`; 14.9M training tokens, so no token is seen twice). Learned positions for
attention only; the linear mixers get order from their convolution and decay. One seed unless noted. Val loss (64 x 256 fixed
validation tokens) against tokens seen:

| mixer | 1.0M | 2.0M | 3.1M | 4.1M | 5.1M | 6.1M | s / step |
|---|---|---|---|---|---|---|---|
| softmax attention (seed 0) | 3.823 | 3.327 | 3.035 | 2.876 | 2.765 | **2.708** | 0.9 |
| softmax attention (seed 1) | 3.822 | 3.348 | 3.048 | 2.872 | 2.759 | **2.704** | 0.9 |
| delta, dk 32 | 3.576 | 3.182 | 2.966 | 2.822 | 2.733 | **2.685** | 1.3 |
| **gdn, dk 32** (seed 0) | 3.449 | 3.057 | 2.833 | 2.708 | 2.613 | **2.564** | 1.9 |
| **gdn, dk 32** (seed 1) | 3.440 | 3.045 | 2.836 | 2.705 | 2.608 | **2.554** | 1.9 |
| gdn, dk 32, ternary q, k (float v) | 3.489 | 3.136 | 2.929 | 2.790 | 2.702 | **2.652** | 1.9 |
| gdn, dk 32, ternary q, k, v | 3.714 | 3.451 | 3.295 | 3.190 | 3.100 | 3.052 (integer state: 3.052) | 1.9 |
| tgdn, dt 16, ternary q, k (float v) | 3.661 | 3.238 | 3.041 | 2.884 | 2.769 | 2.713 | 2.8 |
| tgdn, dt 16, ternary q, k, v | 3.960 | 3.552 | 3.422 | 3.294 | 3.210 | 3.164 (integer state: 3.164) | 2.8 |

- **Every fully linear mixer beats softmax attention per token here**, and the gated delta rule by the most:
  2.564 / 2.554 against 2.708 / 2.704 (two seeds each, 0.15 nats; the seed spread is 0.01). Delta alone: 2.685.
  At this size and context (256 tokens, 4 layers) the linear layers' recency bias (the decay, the convolution) is
  worth more than attention's exact recall; it says nothing yet about long contexts or larger models.
- **Ternary keys are nearly free, ternary values are not.** Ternary q, k cost 0.09 (2.652, still ahead of
  attention); ternary values on top cost another 0.4 (3.052). With ternary keys the state update is already
  additions of rows plus one scalar times a dv-vector per token and head; ternary values only make that vector
  ternary.
- **Triadic keys do not help the LM** at this size: 2.713 with ternary q, k against 2.652 for the 32-wide ternary
  keys (and 3.164 vs 3.052 fully ternary). Their capacity is what recall needs; short-context language prefers the
  plain gated layer.
- **The integer state update loses nothing**: the fully ternary models give the same val loss through
  linear/intref.py's integer core (3.0517 vs 3.0517, 3.1639 vs 3.1641).
- Per step on the CPU the linear mixers are slower (1.3-2.8 s vs 0.9 s): the parallel training form does O(T²)
  work like attention plus a triangular solve; a chunkwise form would fix it. Decode is where linear wins (below).

## One set of weights, two attention modes (`dual` layers)

Like the hybrid's AR + diffusion modes (docs/diffusion.md: same weights, different mask), a `dual` layer runs either
softmax attention or the gated delta rule on the **same** q, k, v projections and output matrix; the linear mode adds
only its small extras (β, the decay gate, the convolution, the output gate: 6% more parameters). Learned positions
feed both. The mode is chosen per layer at each forward (`forward(..., modes="slls")`), so one checkpoint can run all
softmax, all linear, or any mixture. Training schemes (`linear/lm.py --mixers dual,dual,dual,dual --scheme X`):

- `alt`: one whole mode per step, alternating; `rand`: one whole mode per step, at random;
- `sum`: both whole modes every step, losses averaged (two forward passes per step);
- `layer`: a random softmax / linear choice per layer and its complement every step (two forward passes), so every
  layer trains in both modes and the model sees mixtures.

Same LM as above (4 layers, d128, 1500 steps, 6.1M tokens). Val loss by inference mode (s = softmax, l = linear, per
layer from the bottom), against the separately trained models (attention 2.708 / 2.704, gdn 2.564 / 2.554):

| scheme | llll | ssss | slll | llls | slsl |
|---|---|---|---|---|---|
| alt (seeds 0, 1) | 2.739 / 2.734 | 2.889 / 2.898 | 3.044 / 2.869 | 3.074 / 3.147 | 3.313 / 3.112 |
| rand (seeds 0, 1) | 2.798 / 2.896 | 2.988 / 3.113 | 3.034 / 3.110 | 3.072 / 3.143 | 3.210 / 3.305 |
| **sum** | **2.594** | **2.736** | 2.761 | 2.959 | 3.091 |
| **layer** | 2.629 | 3.201 | **2.658** | **2.649** | **2.697** |

- **Sharing costs little when both modes train every step**: `sum` is 0.03 behind each separate model (2.594 vs
  2.56; 2.736 vs 2.71) with one set of weights. It also does twice the forward passes of `alt` / `rand` (each mode
  gets 1500 updates there, 750 in `alt`), so part of its lead is compute.
- **Alternating beats random** on both seeds, by 0.06-0.16, and varies less between seeds (all-linear 2.739 / 2.734
  vs 2.798 / 2.896): random draws give runs of one mode, which the other mode then has to recover from.
- **Only `layer` makes mixtures work**: one softmax layer among linear ones scores 2.65-2.66, two 2.70; under the other
  schemes mixtures are 0.2-0.5 worse than either pure mode. Its all-softmax mode is poor (3.20): with per-layer coin
  flips the all-softmax combination is rarely trained. Adding the two pure losses to `layer` would cover them (three
  or four passes per step): not run.
- No mixture beats pure linear on this short-context LM: the linear mode is already the better one at 256 tokens.
  Where a softmax layer should pay is exact recall and long contexts (MQAR above); the dual model on MQAR is untested.
- One seed for `sum` and `layer`.

## The integer layer in tern

`examples/linear_attn_int.tern` runs the ternary gated delta rule in integers (spec: `linear/intref.py`). The state
is int64 in Q24, α and β in Q16, the 1/sqrt(n) of a key with n nonzeros `isqrt(floor(2^32 / n))` in Q16; reads and
writes are the triadic memory's weighted gather / scatter (`take_wsum`, `scatter_wadd`) with the trits as weights.
`tests/test_linear_attn.py` checks it against the spec bit for bit, interpreted and compiled (here: x86-64, via
tern/x86.py), and checks that the spec is the float delta rule up to rounding: as a model's mixer (`int_mixer`) its outputs
agree with the float recurrence to ~1e-5 relative, and the trained fully ternary models above score the same through
it (MQAR recall 0.870 both ways, LM val loss to 1e-4). Getting there took three fixes, each
now in the spec: β in Q16, not Q8 (0.2% error per write, which the per-head RMSNorm magnified on heads with a
small output); a threshold on the straight-through codes before taking signs (`soft + (hard − soft)` leaves 1e-9
where the trit is 0); and the read divided by sqrt(m) before the RMSNorm (its eps does not scale).

Decode cost per token, compiled (x86-64, one shared core, 4 heads, dk = dv = 32): 68 µs at T = 1024, 73 µs at 4096,
76 µs at 16384 (`linear_attn_int bench 16384`). It is flat in T; softmax attention's per-token cost and cache grow
with T.

## Caveats and next steps

- Tiny models, synthetic recall, a 6M-token LM, one or two seeds; CPU only. The gated delta rule's 0.15-nat lead
  over attention held on two seeds whose spread was 0.01; the smaller LM gaps (delta vs attention 0.02, the costs of
  ternary and triadic keys) are one seed each. The recall gaps (0.2-0.4 vs 0.95) are far larger than the seed
  spread of the recipe (0.953 / 0.955 / 0.958), but the ungated variant's seeds disagreed (0.950 / 0.380).
- MQAR measures in-context recall only. Long-context retrieval at real scale is where linear layers usually lose
  to attention: the hybrids in production keep some softmax layers (docs/next_pretraining.md).
- The parallel form is O(T²) in training. A chunkwise form (triadic/train_memory.py's `chunked_delta`, with the
  gate) is the next step for longer sequences.
- Next: the recipe in the integer hybrid's trainer (tern) in place of some attention layers, longer runs and more
  seeds, sparse-index writes (only the nonzero rows of kx ⊗ ky) in the tern layer.

## Commands

```sh
uv pip install "jax[cpu]" optax                      # not project dependencies
sh linear/run.sh linear/jobs_fused256.txt             # MQAR grid; also jobs_fused256_b..e.txt
uv run python -m linear.prep_data                     # data/ts_small (downloads 80 MB)
sh linear/run.sh linear/jobs_lm.txt linear.lm          # LM runs
uv run python -m linear.mqar --mixers tgdn --dt 16 --tern --gate-init slow --pairs 256 --keys 512 --fused --curriculum
uv run python -m tern examples/linear_attn_int.tern streams.npz out.npy   # arrays qt, kt, V, B, A
uv run python -m tern.compiler examples/linear_attn_int.tern -o lai && ./lai bench 16384
uv run pytest -q tests/test_linear_attn.py
```
