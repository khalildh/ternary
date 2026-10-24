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

**The recipe** (`tgdn --dt 16 --tern --gate-init slow`, optionally `--vbits 2`):

1. **Triadic keys from two sparse ternary codes.** Each of kx, ky is a 16-wide ternary code; their outer product is a
   256-wide key with a few nonzeros. The key width, which sets the capacity, grows as dt² while the projections grow
   as 2 dt, and a write touches only the rows where both codes are nonzero.
2. **The delta rule** (write only the error of the current read).
3. **A decay gate α**, initialized close to 1 (`slow`: α in [0.99, 0.9999]).
4. **A causal convolution** on q, k, v, with SiLU on v only.
5. **RMSNorm and a SiLU output gate**, with W_g initialized at std 1/sqrt(D).

With ternary q, k and v the state update is additions plus three per-token scalars (α, β, 1/sqrt(n)); the tern
layer below is that, in integers.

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
| tgdn, dt 16, ternary codes, Mamba gate init (seed 1; seed 0 sat at chance to step 1.5k, stopped) | 8,192 | 1.000 / 0.997 / 0.953 (step 5.5k) |
| tgdn, dt 16, ternary codes, no gate | 8,192 | 1.000 / 0.997 / 0.950 |
| tgdn, dt 16, ternary codes, SiLU on q, k | 8,192 | 0.999 / 0.979 / 0.833 |
| triadic/README.md section 32: tripos, one cube | 8,192 | 0.553 / 0.265 / 0.122 |

- **The triadic ternary key is the lever.** At the same 8,192 numbers per head it recalls 0.95 at 256 pairs where
  a dense 256-wide key recalls 0.20-0.28, and the repo's earlier triadic cube 0.12. It is a 3x improvement over the
  best 1,024-number linear state (delta, 0.42) for 8x the state, and still short of attention (1.000) at about half
  attention's numbers at T = 272. Attention's cache grows with T; this state does not.
- **Ternary codes make the triadic key trainable.** With float codes the same layer never left chance. Ternary codes
  do not help the dense keys much (0.20 → 0.28).
- **The gate costs recall at small key width** (gdn 0.22 vs delta 0.42 at dk 32), and is neutral with triadic keys
  (0.95 with or without). It is kept for language modelling, where it helps (below).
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
attention only; the linear mixers get order from their convolution and decay. One seed. Val loss (64 x 256 fixed
validation tokens) against tokens seen:

| mixer | 1.0M | 2.0M | 3.1M | 4.1M | 5.1M | 6.1M | s / step |
|---|---|---|---|---|---|---|---|
| softmax attention | 3.823 | 3.327 | 3.035 | 2.876 | 2.765 | **2.708** | 0.9 |
| delta, dk 32 | 3.576 | 3.182 | 2.966 | 2.822 | 2.733 | **2.685** | 1.3 |
| gdn, dk 32 | 3.449 | 3.057 | 2.833 | 2.708 | 2.613 | GDN_FINAL | 1.9 |
| tgdn, dt 16, ternary q, k, v (gate: Mamba init) | 3.960 | TGDN_ROW |

RESULTS_LM_NOTES

## The integer layer in tern

`examples/linear_attn_int.tern` runs the ternary gated delta rule in integers (spec: `linear/intref.py`). The state
is int64 in Q24, α and β in Q16, the 1/sqrt(n) of a key with n nonzeros `isqrt(floor(2^32 / n))` in Q16; reads and
writes are the triadic memory's weighted gather / scatter (`take_wsum`, `scatter_wadd`) with the trits as weights.
`tests/test_linear_attn.py` checks it against the spec bit for bit, interpreted and compiled (here: x86-64, via
tern/x86.py), and checks that the spec is the float delta rule up to rounding: swapped into a trained model
(`int_mixer`) the outputs agree with the float recurrence to ~1e-5 relative. Getting there took three fixes, each
now in the spec: β in Q16, not Q8 (0.2% error per write, which the per-head RMSNorm magnified on heads with a
small output); a threshold on the straight-through codes before taking signs (`soft + (hard − soft)` leaves 1e-9
where the trit is 0); and the read divided by sqrt(m) before the RMSNorm (its eps does not scale).

Decode cost per token, compiled (x86-64, one shared core, 4 heads, dk = dv = 32): 68 µs at T = 1024, 73 µs at 4096,
76 µs at 16384 (`linear_attn_int bench 16384`). It is flat in T; softmax attention's per-token cost and cache grow
with T.

INT_EVAL_RESULTS

## Caveats and next steps

- Tiny models, synthetic recall, a 6M-token LM, one or two seeds; CPU only. The LM differences (0.02-0.1 nats) are
  within what seeds move at this size (docs/research_status.md); the recall differences (0.2 vs 0.95) are not.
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
