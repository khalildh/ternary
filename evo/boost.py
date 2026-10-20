"""Integer readout-credit training (forward-only): the numpy reference of examples/evo_boost.tern (same bits).

The idea of Noise's "Boost" record (github.com/qlabs-eng/noise): measure each example's credit exactly at an
activation by moving it and evaluating the loss forward, then take one local step from that measurement.
A per-example loss depends only on that example's activations, so every example is its own experiment: all
examples are moved at once with no interference, and a full set of moves (one per coordinate) gives each
example's credit in full. No backward pass, no autograd, no transposed weight product; the learning signal
is a difference of two forward evaluations of the loss.

Network (as evo/int_es.py): x = pixels >> 1 (0..127) -> trits W1 -> p = x @ W1 -> pre = H p - rowsum(p),
h = max(pre, 0) (centered ReLU) -> trits W2 -> z = h @ W2, int64 logits.

Loss (per example, integer): multiclass hinge  L = sum over c != y of max(0, z_c - z_y + M),
M = rshr(rowsum(h), MSHIFT): the margin scales with the example's hidden activity, so the loss is scale-aware.

One step on a batch of B examples (b = rand32([B], seed + 2, step) mod N):

    logit credit    gz[b, c] = L_b(z + e_c) - L_b(z - e_c)                       (20 moves per example)
    unit credit     gp[b, j] = L_b(z(p + e_j)) - L_b(z(p - e_j))                (2 H moves per example)
                    moving p_j by s moves pre_j by s (H - 1) and every other pre_k by -s (the centering), so
                    z(p + s e_j) = (max(pre - s, 0) @ W2) + (max(pre_j + s (H - 1), 0) - max(pre_j - s, 0)) W2[j]
                    (a forward pass of the moved stream: the shared part once, each move's own unit added)
    local steps     G2 = h^T @ gz, G1 = x^T @ gp: moving trit W2[j, c] by 1 moves z_c by h_j, and moving W1[i, j]
                    by 1 moves p_j by x_i (both products are linear in the weight), so these weight the
                    measured credits by how far each weight moves its site (the writers' rule of Boost)
    scale           G >> s with s the smallest shift that leaves max |G| < 2^30 (the update needs int32)
    update          the integer latent-free trit update (tern/intref_update.py = examples/trit_update.tern)

A backprop baseline (--method bp) runs the same network, loss and update with the hinge loss's subgradient
from a backward pass; on this network the two agree except where a move crosses a kink of the loss.

    uv run python evo/boost.py export                       # data/evo/*.npy (int8 pixels, as int_es.py)
    uv run python evo/boost.py run --steps 30               # the tern program's setting: trace + trits
    uv run python evo/boost.py full --seconds 180 --seed 0  # all of MNIST, test accuracy
"""

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from ternary.paths import RUNS  # noqa: E402
from tern import intref_update as iu  # noqa: E402
from evo.int_es import A0, DATA, quantize, rand32, steps  # noqa: E402


def rshr(v, s):
    return (v + (1 << (s - 1))) >> s if s > 0 else v


def hinge(z, zy, m):
    """Per-row hinge sum over all classes of max(0, z_c - z_y + m) minus the true class's own term max(0, m)."""
    return np.maximum(z - zy + m, 0).sum(-1) - np.maximum(m[..., 0], 0)


def mm(a, b):
    """a @ b of int64 matrices, through float64 when that is exact (every partial sum below 2^53)."""
    bound = int(np.abs(a).max(initial=0)) * int(np.abs(b).max(initial=0)) * a.shape[-1]
    if bound >= 1 << 53:
        return a @ b
    return np.rint(a.astype(np.float64) @ b.astype(np.float64)).astype(np.int64)


def fit30(G, bits=30):
    """G >> s (rounded), s the smallest shift with max |G| < 2^bits."""
    m = int(np.abs(G).max(initial=0))
    s = max(0, m.bit_length() - bits)
    return rshr(G, s)


class Boost:
    def __init__(self, x, y, H=64, B=64, ETA=3000, GAMMA=100, MSHIFT=4, seed=1, method="boost"):
        self.x, self.y = x.astype(np.int64), y.astype(np.int64)
        self.H, self.B, self.ETA, self.GAMMA, self.MSHIFT, self.seed = H, B, ETA, GAMMA, MSHIFT, seed
        self.method = method
        self.W1 = steps(rand32((784, H), seed, 0), A0).astype(np.int8)
        self.W2 = steps(rand32((H, 10), seed + 1, 0), A0).astype(np.int8)
        self.s1 = iu.TrainState(784, H, seed + 3)
        self.s2 = iu.TrainState(H, 10, seed + 4)
        self.t = 0

    def forward(self, x):
        p = mm(x, self.W1.astype(np.int64))
        pre = self.H * p - p.sum(-1, keepdims=True)
        h = np.maximum(pre, 0)
        return pre, h, mm(h, self.W2.astype(np.int64))

    def margin(self, h):
        return rshr(h.sum(-1, keepdims=True), self.MSHIFT)

    def credits(self, pre, h, z, y):
        """The measured credits: gz (B, 10) at the logits, gp (B, H) at the layer-1 outputs p."""
        W2 = self.W2.astype(np.int64)
        m = self.margin(h)
        B = len(y)
        rows = np.arange(B)
        # logit moves: z +- e_c (c = y moves z_y, so every hinge term)
        gz = np.zeros((B, 10), np.int64)
        for c in range(10):
            for s in (1, -1):
                zc = z.copy()
                zc[:, c] += s
                gz[:, c] += s * hinge(zc, zc[rows, y][:, None], m)
        # unit moves: p +- e_j, every j at once; logits (B, H, 10) per sign, one class at a time
        gp = np.zeros(pre.shape, np.int64)
        w2y = W2[:, y].T                                   # (B, H): W2[j, y_b]
        for s in (1, -1):
            hm = np.maximum(pre - s, 0)
            Z = mm(hm, W2)                                 # (B, 10): the shared part
            dlt = np.maximum(pre + s * (self.H - 1), 0) - hm   # (B, H): each move's own unit
            zy = Z[rows, y][:, None] + dlt * w2y           # (B, H)
            L = np.zeros(pre.shape, np.int64)
            for c in range(10):
                L += np.maximum(Z[:, c:c + 1] + dlt * W2[:, c] - zy + m, 0)
            gp += s * (L - np.maximum(m, 0))
        return gz, gp

    def backprop(self, pre, h, z, y):
        """The hinge loss's subgradient by a backward pass (the baseline): dL/dz, then dL/dp."""
        W2 = self.W2.astype(np.int64)
        m = self.margin(h)
        rows = np.arange(len(y))
        act = (z - z[rows, y][:, None] + m > 0).astype(np.int64)
        act[rows, y] = 0
        gz = act.copy()
        gz[rows, y] = -act.sum(-1)
        dpre = mm(gz, W2.T) * (pre > 0)
        gp = self.H * dpre - dpre.sum(-1, keepdims=True)
        return 2 * gz, 2 * gp                              # the central differences' scale (moves of +-1)

    def step(self):
        b = rand32((self.B,), self.seed + 2, self.t) % len(self.x)
        x, y = self.x[b], self.y[b]
        pre, h, z = self.forward(x)
        loss = int(hinge(z, z[np.arange(len(y)), y][:, None], self.margin(h)).sum())
        gz, gp = (self.credits if self.method == "boost" else self.backprop)(pre, h, z, y)
        G2 = fit30(mm(h.T, gz))
        G1 = fit30(mm(x.T, gp))
        f1 = iu.apply_update(self.W1, self.s1, G1, self.ETA, self.GAMMA)
        f2 = iu.apply_update(self.W2, self.s2, G2, self.ETA, self.GAMMA)
        self.t += 1
        return loss, f1 + f2

    def correct(self, x, y):
        return int((self.forward(x.astype(np.int64))[2].argmax(-1) == y).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "full"])
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--seconds", type=float, default=180)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--eta", type=int, default=3000)
    ap.add_argument("--gamma", type=int, default=100)
    ap.add_argument("--mshift", type=int, default=4)
    ap.add_argument("--method", choices=["boost", "bp"], default="boost")
    ap.add_argument("--val", action="store_true", help="score on validation images 55,000-59,999 (tuning)")
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=os.path.join(RUNS, "evo", "boost_ref"))
    args = ap.parse_args()
    kw = dict(H=args.hidden, B=args.batch, ETA=args.eta, GAMMA=args.gamma, MSHIFT=args.mshift, seed=args.seed,
              method=args.method)
    if args.cmd == "run":  # the tern program's exact setting: exported subset, fixed steps
        x, y = np.load(os.path.join(args.data, "xtr.npy")), np.load(os.path.join(args.data, "ytr.npy"))
        xt, yt = np.load(os.path.join(args.data, "xte.npy")), np.load(os.path.join(args.data, "yte.npy"))
        bo = Boost(x, y, **kw)
        for t in range(args.steps):
            loss, flips = bo.step()
            print(f"step {t} loss {loss} flips {flips}")
        print(f"test {bo.correct(xt, yt)} / {len(yt)}")
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        np.save(args.out + "_w1.npy", bo.W1)
        np.save(args.out + "_w2.npy", bo.W2)
        return
    from evo.ternary_evo import load_mnist
    (xtr, ytr), (xva, yva), (xte, yte) = load_mnist()
    xe, ye = (xva, yva) if args.val else (xte, yte)
    bo = Boost(quantize(xtr), ytr, **kw)
    xq = quantize(xe)
    t0, curve = time.time(), []
    while time.time() - t0 < args.seconds:
        if bo.t % 200 == 0:
            curve.append(dict(t=round(time.time() - t0, 1), step=bo.t, acc=bo.correct(xq, ye) / len(ye)))
            print(curve[-1], flush=True)
        bo.step()
    final = bo.correct(xq, ye) / len(ye)
    split = "val" if args.val else "test"
    res = dict(method=f"int-{args.method}", seed=args.seed, seconds=args.seconds, steps=bo.t, final=final,
               split=split, curve=curve, settings=kw, fwd=bo.t * args.batch)
    os.makedirs(os.path.join(RUNS, "evo"), exist_ok=True)
    with open(os.path.join(RUNS, "evo", f"int-{args.method}{args.tag}_{split}_s{args.seed}.json"), "w") as f:
        json.dump(res, f)
    print(f"FINAL int-{args.method} {split}={final:.4f} steps={bo.t}")


if __name__ == "__main__":
    main()
