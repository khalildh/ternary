# The Self-Assembling Motif (SAM) in tern

`examples/sam.tern` implements the learning circuit of Liao, Ziyin, Gan, Cheung, Harnett and Poggio, *How
biological synapses self-assemble gradient learning* (PNAS 2026, arXiv:2412.20018v2). It follows their SI
Algorithm 2, the formulation the paper's theory uses. The program trains an MLP with **no weight transport and no
derivative computation**. Two streams of neurons carry the signals:

- the **upstream** stream does inference;
- the **downstream** stream carries the error back.

Each motif (one layer step) joins them with four plastic pathways, and one local heterosynaptic rule trains all of
them. Every synapse changes by its own postsynaptic feedback signal times its presynaptic activity, minus a
decay.

| pathway | shape | role | drive (batch mean) |
|---|---|---|---|
| `W_l` up → up | d_{l+1} × d_l | inference weights | `(gate(H_{l+1}) ⊙ Ab_{l+1} Vb_lᵀ)ᵀ A_l` |
| `Wb_l` down → down | db_l × db_{l+1} | carries the error down | `(A_l V_lᵀ)ᵀ Ab_{l+1}` |
| `V_l` up → down | db_l × d_l | modulates, does not drive | `Ab_lᵀ A_l` |
| `Vb_l` down → up | d_{l+1} × db_{l+1} | delivers the error to `W_l` | `A_{l+1}ᵀ Ab_{l+1}` |

The forward pass is `H_{l+1} = A_l W_lᵀ`, with `A_l = relu(H_l)` and linear logits at the top. The downstream
stream starts from the per-sample error `Ab_L = onehot(y) − softmax(A_L)` and runs `Ab_l = Ab_{l+1} Wb_lᵀ`. The
default backward nonlinearity is the identity (D_d = I), as in the paper's benchmark runs.

None of the four matrices is wired to another. All start random, and the alignment between the streams has to
form during training. With equal rates on `V_{l+1}` and `Vb_l`, their shared Hebbian drive cancels in
`E_v = V_{l+1} − Vb_lᵀ`. `E_v` then decays by the weight decay alone, whatever the data (the paper's Lemma 1;
`test_interstream_alignment_decays_by_the_decay_alone` checks the recurrence exactly). The paper's main result is
that once these alignments hold, the update on `W_l` is SGD preconditioned by the positive semidefinite matrix
`D Vb Vbᵀ D`, a learning rate that is itself learned.

The program has three baselines, each a special case of the same code. All three freeze `V` and `Vb` to the
identity and turn on the backward ReLU gate:

- `bp`: backpropagation, `Wb_l = W_lᵀ` copied every step. Its drive equals the true gradient: cosine 1, a test.
- `fa`: feedback alignment, `Wb` fixed and random.
- `kp`: Kolen–Pollack, `Wb` learned by the same rule as `W`. The paper notes that this is SAM with identity
  cross-connections.

## Running

```sh
uv run --with scikit-learn python -m sam.digits --compiled           # every mode, 60 epochs, on the 8x8 digits
uv run --with scikit-learn python -m sam.digits --modes sam --widen 4
uv run --with scikit-learn python -m sam.digits --ref                # the numpy reference instead
uv run python -m tern examples/sam.tern xtr.npy ytr.npy xte.npy yte.npy [mode] [epochs] [hidden] [widen] [lr] [seed]
```

The update is SGD with momentum and weight decay on `grad = −s · drive`, as in the paper's PyTorch runs:
`buf = buf·0.9 + (P·wd − drive·s)`, then `P = P − buf·lr`. The rate scales s and decays wd are the paper's
CIFAR-10 settings: s_W = 1, s_Wb = 0.8, s_V = s_Vb = 0.8, wd = 0.001 on W and Wb, 0.01 on V and Vb. The batch
is 32 and lr is 0.005.

**Exactness.** The program uses only float64 tensor ops whose order is fixed (left-fold products and sums, libm
`exp` / `log`). `sam/ref.py` does the same operations in the same order in numpy, so the tern run reproduces it
bit for bit: the same loss every epoch, in every mode. The compiled program prints the same output as the
interpreter. tests/test_sam.py checks both.

## Results: 8×8 digits

The data is scikit-learn's digits, split 1204 / 593 (`ebm/digits.py`'s split), pixels / 16. The net is
64-64-64-10. Each run is 60 epochs; 3 seeds per row. "cos" is the cosine between a mode's drive on `W_0` / `W_1`
and the true backprop gradient through the current weights, on 128 test digits at the end.

| mode | test accuracy (%) | cos W_0 | cos W_1 |
|---|---|---|---|
| bp | 96.5 ± 0.7 | 1.00 | 1.00 |
| fa | 95.8 ± 0.9 | 0.42 | 0.58 |
| kp | 96.1 ± 0.4 | 0.79 | 0.72 |
| **sam** | 95.8 ± 0.7 | 0.60 | 0.70 |
| **sam, downstream 4× wider** | 96.5 ± 0.3 | 0.70 | 0.67 |

On a task this small every rule reaches about 96%, and the differences are within seed noise. The paper's gaps
appear on CIFAR-10, SVHN and STL-10. Here the useful measurements are:

- **The gradient self-assembles.** SAM starts with four random matrices and no correspondence between the
  streams. Its drives on the hidden weights end up pointing 0.6–0.7 along the true gradient, clearly better than
  feedback alignment's fixed random feedback and close to Kolen–Pollack, which is given the identity
  cross-connections.
- **Wider feedback helps a little.** A 4× wider downstream gives the best SAM accuracy and the lowest variance.
  The paper reports the same effect (best at 5–8× the parameters).

## Stability

SAM is less stable than the baselines. The paper reports this too (its divergent 4-hidden-layer run, and its
learning-rate grids).

- At lr 0.02 every baseline trains, but SAM diverges within a few epochs. In the first motif, W_0, Wb_1, V_1
  and Vb_0 grow together multiplicatively, and only the decay holds them back. lr 0.005 is stable.
- At the same rates, a wider downstream diverges: 2× wider at lr 0.005, 4× wider even at lr 0.001. The Hebbian drives of V and Vb sum
  coherently over the downstream width. So the program divides s_V and s_Vb by the widening factor, which keeps
  them equal (Lemma 1 needs that) and makes wide runs stable.

## Trit weights

With `trits` set (the 11th argument; `sam/ref.py`: `Config(trits=True)`), every weight matrix in every mode is
ternary. That covers W, W̄, V and V̄; at the start 2/3 of the trits are nonzero. Each matrix is trained by the
repo's latent-free trit update (`examples/trit_update.tern`, spec `tern/intref_update.py`), in place of SGD:

- **The input.** The update gets the drive as its gradient, `G = −round(dP / max|dP| · 2^20)`. It normalizes by a
  running RMS, so the scale doesn't matter, and it descends, hence the sign.
- **Settings.** The gain is `eta` = 3000 and the accumulator decay `gamma` = 100 (Q16). There is no weight decay and
  no lr.
- **Layer scale.** The forward scales each layer by `sqrt(g / (fan_in · density))`, with g = 2 for hidden layers
  and 1 for the logits. The downstream stream is unscaled.

The run stays bit-exact against the reference, and the compiled program matches the interpreter.

Same digits setup, 60 epochs, 3 seeds (2 for the last row):

| mode, all weights ternary | test accuracy (%) | cos W_0 | cos W_1 |
|---|---|---|---|
| bp | 94.6 ± 0.3 | 1.00 | 1.00 |
| fa | 92.8 ± 0.4 | 0.72 | 0.69 |
| kp | 92.5 ± 1.7 | 0.81 | 0.70 |
| **sam** | 84.7 ± 0.6 | 0.71 | 0.60 |
| **sam, downstream 4× wider** | 87.9 ± 1.1 | 0.84 | 0.65 |

SAM learns with trits, but it ends 7–10 points below the trit baselines. What the runs show:

- **The drives still point along the gradient.** The cosines (0.6–0.84) are about as good as feedback alignment's.
  The loss is elsewhere: the ternary steps don't follow a good direction as well.
- **Interstream alignment is loose.** No decay pulls V_{l+1} and V̄_lᵀ together any more. They still come to agree
  on 65–70% of their trits, because clipping at ±1 makes both saturate under the same pushes, but the relative
  mismatch stays at 0.8–0.97.
- **Tighter alignment did not help.** Sharing one accumulator between each V_{l+1} / V̄_lᵀ pair (a non-local
  shortcut, tried in numpy and not in the program) raised their agreement to 85–93% but not the accuracy.
- **Mixed precision is unstable.** With trit W and float V, V̄, W̄, the float pathways run away and the net
  diverges.
- **Wider feedback helps.** A 4× wider downstream gains about 3 points, as it does in float.

## Files

- `examples/sam.tern`: the program (all modes, float or trit weights, diagnostics).
- `sam/ref.py`: the numpy reference, bit for bit.
- `sam/digits.py`: data and driver.
- `tests/test_sam.py`: tern against the reference in every mode (float and trits), compiled against interpreted, Lemma 1, bp's
  cosine of 1, learning on synthetic clusters.
