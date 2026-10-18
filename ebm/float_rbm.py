"""Control for examples/energy_digits.tern: a float64 RBM (±1 visible and hidden units, biases, CD-k or PCD)
trained on the same digits and inpainting the same way (Gibbs with the known pixels clamped, the sign of the
summed samples over the second half of 60 sweeps). Run ebm/digits.py first: it writes the data to --data.

    uv run python -m ebm.float_rbm --data runs/digits [--hidden 128] [--epochs 100] [--lr 0.05] [--k 1] [--pcd]
"""

import argparse

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="the directory with train.npy, test.npy, masks.npy")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--k", type=int, default=1, help="Gibbs steps of the negative phase")
    ap.add_argument("--pcd", action="store_true", help="persistent chains instead of starting at the data")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    xtr = np.load(f"{a.data}/train.npy").astype(np.float64)
    xte = np.load(f"{a.data}/test.npy").astype(np.float64)
    masks = np.load(f"{a.data}/masks.npy").astype(bool)
    rng = np.random.default_rng(a.seed)
    W = rng.normal(0, 0.01, (xtr.shape[1], a.hidden))
    bv, bh = np.zeros(xtr.shape[1]), np.zeros(a.hidden)

    def sample(field):  # ±1 units: P(+1) = sigmoid(2 field)
        return np.where(rng.random(field.shape) < 1 / (1 + np.exp(-2 * field)), 1.0, -1.0)

    B = 64
    pers = sample(np.zeros((B, xtr.shape[1])))
    for _ in range(a.epochs):
        for b in range(0, len(xtr) - B + 1, B):
            v = xtr[b:b + B]
            ph = np.tanh(v @ W + bh)
            vn = pers if a.pcd else v
            for _ in range(a.k):
                vn = sample(sample(vn @ W + bh) @ W.T + bv)
            if a.pcd:
                pers = vn
            phn = np.tanh(vn @ W + bh)
            W += a.lr * (v.T @ ph - vn.T @ phn) / B
            bv += a.lr * (v - vn).mean(0)
            bh += a.lr * (ph - phn).mean(0)
    for m, free in enumerate(masks):
        x = np.where(free, 0.0, xte)
        acc = np.zeros_like(x)
        for s in range(60):
            x = np.where(free, sample(sample(x @ W + bh) @ W.T + bv), xte)
            if s >= 30:
                acc += x
        fill = np.where(free, np.sign(acc), xte)
        print(f"mask {m}: {100 * (fill[:, free] != xte[:, free]).mean():.1f}% of the erased pixels wrong")


if __name__ == "__main__":
    main()
