# Triadic memory with codes learned from the prediction error (a TuckER-style trigram model).
#   x = code(token t-2), y = code(token t-1) from one input table, r = C ×₁ x ×₂ y (a cube read),
#   logits = r · code_out(v) + b_v, trained with cross-entropy (Adam); the cube C and both code
#   tables are learned. --tern k: input and output codes ternarized by |e| > k·rms(e) with a
#   straight-through gradient (annealed in over the first half), as in train_memory.py.
# Same data, test slice and count baselines as lm_trigram.py (tuning slice used for early stopping
# and for the mixture weights).
# usage: python triadic/lm_tucker.py <train tokens> [--n 128] [--tern 1.0] [--epochs 30]
import argparse, time
from pathlib import Path
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

ap = argparse.ArgumentParser()
ap.add_argument("tokens", type=float)
ap.add_argument("--n", type=int, default=128)
ap.add_argument("--tern", type=float, default=0.0)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--batch", type=int, default=1024)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--mem-gb", type=float, default=4.0, help="hard cap on MLX memory")
a = ap.parse_args()
(mx.set_memory_limit if hasattr(mx, "set_memory_limit") else mx.metal.set_memory_limit)(int(a.mem_gb * 2**30))

DATA = Path(__file__).resolve().parent.parent / "data"
V, NTUNE, NTEST = 8192, 5000, 50000
train = np.array(np.memmap(DATA / "train.bin", dtype=np.uint16, mode="r")[:int(a.tokens)], dtype=np.int64)
valid = np.array(np.memmap(DATA / "valid.bin", dtype=np.uint16, mode="r")[:NTUNE + NTEST + 2], dtype=np.int64)
tune = (valid[:NTUNE], valid[1:NTUNE + 1], valid[2:NTUNE + 2])
test = (valid[NTUNE:NTUNE + NTEST], valid[NTUNE + 1:NTUNE + NTEST + 1], valid[NTUNE + 2:NTUNE + NTEST + 2])
A, B, Z = train[:-2], train[1:-1], train[2:]

# ---------- count baselines (as lm_trigram.py) ----------
uni = np.bincount(train, minlength=V) + 1.0
pu_of = lambda z: uni[z] / uni.sum()
def keyed(k): return np.unique(k, return_counts=True)
bi_k, bi_c = keyed(B * V + Z); c1_k, c1_c = keyed(B)
tri_k, tri_c = keyed((A * V + B) * V + Z); c2_k, c2_c = keyed(A * V + B)
def lookup(keys, ks, cs):
    i = np.minimum(np.searchsorted(ks, keys), len(ks) - 1)
    return np.where(ks[i] == keys, cs[i], 0).astype(np.float64)
def pb_of(b, z): return lookup(b * V + z, bi_k, bi_c) / np.maximum(lookup(b, c1_k, c1_c), 1)
def pt_of(a_, b, z): return lookup((a_ * V + b) * V + z, tri_k, tri_c) / np.maximum(lookup(a_ * V + b, c2_k, c2_c), 1)
seen = lookup(test[0] * V + test[1], c2_k, c2_c) > 0
def fit_mix(pm_t, pb_t, pu_t):
    best = None
    for l3 in np.linspace(0, 0.95, 20):
        for l2 in np.linspace(0, 0.98 - l3, 20):
            loss = -np.log(l3 * pm_t + l2 * pb_t + (1 - l2 - l3) * pu_t).mean()
            if best is None or loss < best[0]: best = (loss, l3, l2)
    return best[1:]
def report(name, nll):
    print(f"{name:<44} | loss {nll.mean():.3f} | seen ctx {nll[seen].mean():.3f} | unseen ctx {nll[~seen].mean():.3f}", flush=True)

pu_t, pb_t, pt_t = pu_of(tune[2]), pb_of(tune[1], tune[2]), pt_of(*tune)
pu_e, pb_e, pt_e = pu_of(test[2]), pb_of(test[1], test[2]), pt_of(*test)
print(f"train tokens {a.tokens:.0e}, n={a.n}, tern={a.tern}, test {NTEST} tokens ({seen.mean():.0%} seen contexts)")
l3, l2 = fit_mix(pt_t, pb_t, pu_t)
report("trigram counts (interp.)", -np.log(l3 * pt_e + l2 * pb_e + (1 - l2 - l3) * pu_e))
lb = min(np.linspace(0, 0.99, 34), key=lambda l: -np.log(l * pb_t + (1 - l) * pu_t).mean())
report("bigram counts (interp.)", -np.log(lb * pb_e + (1 - lb) * pu_e))

# ---------- the model ----------
def code(e, alpha):
    soft = e / mx.sqrt(mx.sum(e * e, -1, keepdims=True) + 1e-6)
    if a.tern <= 0: return soft
    rms = mx.sqrt(mx.mean(e * e, -1, keepdims=True) + 1e-12)
    t = mx.where(mx.abs(e) > a.tern * rms, mx.sign(e), 0.0)
    hard = t / mx.sqrt(mx.maximum(mx.sum(t * t, -1, keepdims=True), 1.0))
    return soft + alpha * mx.stop_gradient(hard - soft)

class Tucker(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.e_in = mx.random.normal((V, n))
        self.e_out = mx.random.normal((V, n))
        self.C = mx.random.normal((n, n, n)) / n          # the cube
        self.scale = mx.array(10.0)                       # logit temperature
        self.bias = mx.array(np.log(uni / uni.sum()).astype(np.float32))
    def __call__(self, xa, ya, alpha):
        x, y = code(self.e_in[xa], alpha), code(self.e_in[ya], alpha)
        n = x.shape[-1]                                   # read(x, y) as (x⊗y) · C: B × n² intermediate,
        r = (x[:, :, None] * y[:, None, :]).reshape(-1, n * n) @ self.C.reshape(n * n, n)   # not B × n³
        r = r / mx.sqrt(mx.sum(r * r, -1, keepdims=True) + 1e-6)
        return self.scale * (r @ code(self.e_out, alpha).T) + self.bias

mx.random.seed(a.seed)
model = Tucker(a.n)
mx.eval(model.parameters())
steps_per_epoch = int(np.ceil(len(A) / a.batch))
total = steps_per_epoch * a.epochs
opt = optim.Adam(learning_rate=optim.cosine_decay(a.lr, total, a.lr * 0.05))
loss_fn = lambda m, xa, ya, z, al: nn.losses.cross_entropy(m(xa, ya, al), z, reduction="mean")
grad_fn = nn.value_and_grad(model, loss_fn)

def probs_of_target(xa, ya, z, alpha=1.0):
    out = []
    for k in range(0, len(xa), 4096):
        L = model(mx.array(xa[k:k + 4096]), mx.array(ya[k:k + 4096]), alpha)
        lp = L - mx.logsumexp(L, axis=-1, keepdims=True)
        out.append(np.array(mx.take_along_axis(lp, mx.array(z[k:k + 4096])[:, None], 1)[:, 0]))
    return np.exp(np.concatenate(out).astype(np.float64))

rng = np.random.default_rng(a.seed)
t0, step, best = time.time(), 0, (np.inf, None)
for ep in range(a.epochs):
    perm = rng.permutation(len(A))
    for k in range(0, len(A), a.batch):
        i = perm[k:k + a.batch]
        alpha = min(1.0, step / (0.5 * total)) if a.tern > 0 else 1.0
        loss, g = grad_fn(model, mx.array(A[i]), mx.array(B[i]), mx.array(Z[i]), mx.array(alpha))
        opt.update(model, g); mx.eval(model.parameters(), opt.state); step += 1
    tl = -np.log(probs_of_target(*tune)).mean()       # evaluation always fully ternary (alpha = 1)
    if tl < best[0]: best = (tl, {k: mx.array(v) for k, v in model.parameters().items()}, ep)
    print(f"epoch {ep + 1:3d} | train {loss.item():.3f} | tune {tl:.3f} | {time.time() - t0:.0f}s", flush=True)
model.update(best[1])
pm_t, pm_e = probs_of_target(*tune), probs_of_target(*test)
report(f"memory, learned codes alone (best epoch {best[2] + 1})", -np.log(pm_e))
l3, l2 = fit_mix(pm_t, pb_t, pu_t)
report(f"memory, learned codes + bi/uni ({l3:.2f}/{l2:.2f})", -np.log(l3 * pm_e + l2 * pb_e + (1 - l2 - l3) * pu_e))
print(f"peak MLX memory {mx.get_peak_memory() / 2**30:.2f} GB", flush=True)
