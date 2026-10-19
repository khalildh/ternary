"""Integer-only SAM: the numpy spec of examples/sam_int.tern (docs/sam.md "Integer-only"), bit for bit.

No floats anywhere. Every tensor is an integer; a layer's int64 sums are brought back to int8 by q8, a per-batch
power-of-two shift: k = max(0, bitlen(max|t|) - 7), q8(t) = clamp(rshr(t, k), -127, 127) (rshr rounds half up).

    forward    A_0 = x (int8);  H_{l+1} = A_l @ W_l^T (W_l trits, int64);  A_l = q8(relu(H_l)),  Z = q8(H_L)
    readout    the integer softmax of docs/integer_training.md on the logits l = (Z - max Z) << ZSHIFT (Q16):
               e = iexp(l) (Q30), S = sum e, p = ((e << 24) + S // 2) // S (Q24);  Ab_L = q8(onehot << 24 - p)
    backward   Ab_l = q8(Ab_{l+1} @ Wb_l^T)                         (bp: q8(gate(H_l) * Ab_{l+1} @ W_l))
    drives     dW_l  = (gate(H_{l+1}) * q8(Ab_{l+1} @ Vb_l^T))^T @ A_l    (Vb_{L-1} = I: Ab_L itself)
               dWb_l = q8(A_l @ V_l^T)^T @ Ab_{l+1};  dV_l = Ab_l^T @ A_l;  dVb_l = A_{l+1}^T @ Ab_{l+1}
    W step     the trit update (tern/intref_update.py) on G = -(dW >> max(0, bitlen(max|dW|) - 30))
    circuit    P <- P + rshr(D, k) - rshr(P, DECAY), k = max(0, bitlen(max|D|) - STEP): the largest change is
               about 2^STEP; V_{l+1} and Vb_l^T get the same drive and the same k, so their Hebbian terms cancel
               in V_{l+1} - Vb_l^T as in the paper's Lemma 1 (up to the decay's rounding)

Init: W ternary (2/3 nonzero), the circuit uniform integers in [-1024, 1023] (r >> 21) - 1024, from tern's rand32.
Modes: sam; bp (backprop through the trits, the ReLU gate on); fa (Wb fixed random).
"""

import numpy as np

from tern.intref import iexp
from tern.intref_bwd import prng_key, rnd32
from tern.intref_update import TrainState, apply_update

I64 = np.int64
A23 = 2863311531
MODES = ("sam", "bp", "fa")


def rand32(shape, seed, ctr):
    return rnd32(np.arange(int(np.prod(shape))), prng_key(seed, ctr)).reshape(shape).astype(I64)


def ternary(shape, seed, ctr):
    r = rand32(shape, seed, ctr)
    return (r < A23 // 2).astype(I64) * 2 - (r < A23).astype(I64)


def circuit(shape, seed, ctr):
    return (rand32(shape, seed, ctr) >> 21) - 1024


def bitlen(v):
    return int(v).bit_length()


def rshr(v, s):
    return v if s <= 0 else (v + (1 << (s - 1))) >> s


def q8(t):
    k = max(0, bitlen(np.abs(t).max(initial=0)) - 7)
    return np.clip(rshr(t, k), -127, 127)


def gate(h, m):
    return np.where(h > 0, m, 0)


class Config:
    def __init__(self, mode="sam", hidden=(64, 64), batch=32, eta=3000, gamma=100, step=6, decay=10, zshift=12,
                 seed=1):
        assert mode in MODES
        self.mode, self.hidden, self.batch, self.eta, self.gamma = mode, list(hidden), batch, eta, gamma
        self.step, self.decay, self.zshift, self.seed = step, decay, zshift, seed


class IntSAM:
    def __init__(self, c, n_in, n_out):
        self.c = c
        d = [n_in] + c.hidden + [n_out]
        L = len(d) - 1
        self.d, self.L, s = d, L, c.seed
        self.W = [ternary((d[l + 1], d[l]), s, 10 + l) for l in range(L)]
        self.Wb = [None] + [circuit((d[l], d[l + 1]), s, 20 + l) for l in range(1, L)]
        self.V = [None] + [circuit((d[l], d[l]), s, 30 + l) for l in range(1, L)]
        self.Vb = [circuit((d[l + 1], d[l + 1]), s, 40 + l) for l in range(L - 1)]
        self.st = [TrainState(d[l + 1], d[l], s * 1000 + l) for l in range(L)]

    def forward(self, x):
        H, A = [None], [x]
        for l in range(self.L):
            h = A[l] @ self.W[l].T
            H.append(h)
            A.append(q8(np.maximum(h, 0)) if l + 1 < self.L else q8(h))
        return H, A

    def readout(self, z, y):
        """the int8 error -dF/dz (scaled) and the correct count."""
        l = (z - z.max(1, keepdims=True)) << self.c.zshift
        e = iexp(l)
        S = e.sum(1, keepdims=True)
        p = ((e << 24) + S // 2) // S
        onehot = (np.arange(z.shape[1])[None, :] == y[:, None]).astype(I64)
        return q8((onehot << 24) - p), int((z.argmax(1) == y).sum())

    def step(self, x, y):
        c, L = self.c, self.L
        H, A = self.forward(x)
        err, correct = self.readout(A[L], y)
        Ab = [None] * (L + 1)
        Ab[L] = err
        for l in range(L - 1, 0, -1):
            Ab[l] = q8(gate(H[l], Ab[l + 1] @ self.W[l])) if c.mode == "bp" else q8(Ab[l + 1] @ self.Wb[l].T)
            if c.mode == "fa":
                Ab[l] = gate(H[l], Ab[l])
        for l in range(L):
            up = Ab[l + 1]
            if c.mode == "sam" and l + 1 < L:
                up = q8(up @ self.Vb[l].T)
            if l + 1 < L:
                up = gate(H[l + 1], up)
            dW = up.T @ A[l]
            k = max(0, bitlen(np.abs(dW).max(initial=0)) - 30)
            w8 = self.W[l].astype(np.int8)
            apply_update(w8, self.st[l], -rshr(dW, k), c.eta, c.gamma)
            self.W[l] = w8.astype(I64)
        if c.mode == "sam":
            dr = []
            for l in range(1, L):
                dr.append((self.Wb, l, q8(A[l] @ self.V[l].T).T @ Ab[l + 1]))
                dr.append((self.V, l, Ab[l].T @ A[l]))
            for l in range(L - 1):
                dr.append((self.Vb, l, A[l + 1].T @ Ab[l + 1]))
            for P, l, D in dr:   # every drive from the pre-step circuit
                k = max(0, bitlen(np.abs(D).max(initial=0)) - c.step)
                P[l] = P[l] + rshr(D, k) - rshr(P[l], c.decay)
        return correct

    def evaluate(self, x, y):
        _, A = self.forward(x)
        return int((A[self.L].argmax(1) == y).sum())

    def mismatch(self):
        """per interior splice, the correlation of V_{l+1} with Vb_l^T in 1/1000 (interstream alignment):
        1000 sum(V Vb^T) // (isqrt(sum V^2) isqrt(sum Vb^2))."""
        from math import isqrt

        out = []
        for l in range(self.L - 1):
            a, b = self.V[l + 1], self.Vb[l].T
            den = isqrt(int((a * a).sum())) * isqrt(int((b * b).sum()))
            out.append(int((a * b).sum()) * 1000 // max(1, den))
        return out


def digits_int(seed=0, test_frac=0.33):
    """scikit-learn's 8x8 digits as int8 pixels 0..16, split as sam/ref.py."""
    from sklearn.datasets import load_digits

    X, y = load_digits(return_X_y=True)
    order = np.random.default_rng(seed).permutation(len(X))
    n_test = int(len(X) * test_frac)
    te, tr = order[:n_test], order[n_test:]
    x = X.astype(I64)
    return x[tr], y[tr].astype(I64), x[te], y[te].astype(I64)


def train(cfg, xtr, ytr, xte, yte, epochs, log=print):
    net = IntSAM(cfg, xtr.shape[1], 10)
    B, N = cfg.batch, len(xtr)
    hist = []
    for ep in range(epochs):
        perm = np.argsort(-rand32((N,), cfg.seed, 1000 + ep), kind="stable")
        cor, nb = 0, 0
        for b in range(0, N - B + 1, B):
            idx = perm[b:b + B]
            cor += net.step(xtr[idx], ytr[idx])
            nb += 1
        te = net.evaluate(xte, yte)
        hist.append((cor, te))
        log(f"{cfg.mode} epoch {ep}: train {cor} test {te}" + (f" corr {net.mismatch()}" if cfg.mode == "sam" else ""))
    return net, hist
