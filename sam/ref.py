"""numpy reference of examples/sam.tern (docs/sam.md): the Self-Assembling Motif of Liao, Ziyin, Gan, Cheung,
Harnett and Poggio, "How biological synapses self-assemble gradient learning" (PNAS 2026, arXiv:2412.20018v2),
SI Algorithm 2, and the baselines it contains as special cases (backprop, feedback alignment, Kolen-Pollack).

Every float operation is the one tern's tensors do, in the same order: products are left folds over the summed
index, row sums left folds, exp the platform libm. So tests/test_sam.py compares the tern program with this
bit for bit.

Notation (batch form, one sample per row). Motifs l = 0 .. L-1, upstream widths d_0 .. d_L, downstream widths
db_1 .. db_L (db_L = d_L: the error enters there).

    forward     A_0 = x;  H_{l+1} = A_l W_l^T;  A_l = relu(H_l) (0 < l < L), A_L = H_L   (logits)
    readout     G = (softmax(A_L) - onehot(y)) / B;  Ab_L = -G B  (the per-sample error, -dF/dh^L)
    backward    Hb_l = Ab_{l+1} Wb_l^T;  Ab_l = Hb_l (D_d = I)  or  gate(H_l) * Hb_l  (D_d = relu')
    drives      dW_l  = (gate(H_{l+1}) * Ab_{l+1} Vb_l^T)^T A_l / B     (gate(H_L) = 1, Vb_{L-1} = I)
                dWb_l = (gate_d(H_l) * A_l V_l^T)^T Ab_{l+1} / B        (l >= 1)
                dV_l  = Ab_l^T A_l / B                                   (l >= 1)
                dVb_l = A_{l+1}^T Ab_{l+1} / B                           (l <= L-2)
    step        SGD with momentum and weight decay on each plastic matrix P, as torch's SGD with grad = -s dP:
                buf = buf MU + (P WD - dP s);  P = P - buf LR.  The cross-stream rates s_V = s_Vb are divided
                by the downstream widening factor (docs/sam.md: at the same rate a wider downstream diverges).

Modes: sam (all four plastic, D_d = I), bp (Wb_l = W_l^T every step, V = Vb = I, D_d = relu'), fa (Wb fixed
random), kp (Wb plastic with W's rate and decay, V = Vb = I, D_d = relu': Kolen-Pollack, SAM with frozen identity
cross-connections).

trits: every plastic matrix is a trit matrix (held as float64 -1 / 0 / +1) trained by the latent-free trit update
(tern/intref_update.py, examples/trit_update.tern) from the drive instead of SGD: G = -round(dP / max|dP| 2^20)
(the update descends G; it normalizes by a running RMS, so the scale is free; no weight decay: the update's
accumulator decay gamma). Init: ternary, 2/3 nonzero. The forward scales each layer: H_{l+1} = (A_l W_l^T) alpha_l,
alpha_l = sqrt(g / (d_l max(density(W_l), 0.001))), g = 2 (hidden) or 1 (logits); the downstream is unscaled.
"""

import ctypes
import ctypes.util
import math

import numpy as np

from tern.intref_bwd import prng_key, rnd32
from tern.intref_update import TrainState, apply_update

F64 = np.float64
MODES = ("sam", "bp", "fa", "kp")
_libm = ctypes.CDLL(ctypes.util.find_library("m") or None)
_libm.exp.restype, _libm.exp.argtypes = ctypes.c_double, [ctypes.c_double]
_libm.log.restype, _libm.log.argtypes = ctypes.c_double, [ctypes.c_double]


def rand32(shape, seed, ctr):
    n = int(np.prod(shape))
    return rnd32(np.arange(n), prng_key(seed, ctr)).reshape(shape)


def uniform(shape, bound, seed, ctr):
    """(r / 2^32 * 2 - 1) * bound, r from tern's rand32 stream."""
    return (rand32(shape, seed, ctr).astype(F64) / 4294967296.0 * 2.0 - 1.0) * bound


def ternary(shape, seed, ctr):
    """trits from rand32: -1 / +1 each with probability 1/3, else 0."""
    r = rand32(shape, seed, ctr)
    return (r < A23 // 2).astype(F64) * 2.0 - (r < A23).astype(F64)


A23 = 2863311531   # 2/3 * 2^32
TRIT_SEED = {"W": 0, "Wb": 10, "V": 20, "Vb": 30}


def to_grad(D):
    """the drive as the trit update's int64 gradient: -round(D / max|D| 2^20) (0 for D = 0)."""
    m = np.abs(D).max()
    if m == 0.0:
        return np.zeros(D.shape, np.int64)
    return -np.round(D / m * 1048576.0).astype(np.int64)


def mm(a, b):
    """a @ b as tern's float matmul: a left fold over k, products rounded, no fused multiply-add."""
    r = a[:, 0:1] * b[0:1, :]
    for k in range(1, a.shape[1]):
        r = r + a[:, k:k + 1] * b[k:k + 1, :]
    return r


def rowsum(a):
    r = a[:, 0].copy()
    for k in range(1, a.shape[1]):
        r = r + a[:, k]
    return r


def fmap(f, a):
    return np.fromiter((f(float(v)) for v in a.ravel()), F64, a.size).reshape(a.shape)


def gate(h, m):
    return np.where(h > 0.0, m, 0.0)


class Config:
    def __init__(self, mode="sam", hidden=(64, 64), widen=1, batch=32, lr=0.005, mu=0.9, s_w=1.0, s_wb=0.8,
                 s_v=0.8, s_vb=0.8, wd_w=0.001, wd_v=0.01, seed=1, trits=False,
                 eta=3000, gamma=100):
        assert mode in MODES
        self.mode, self.hidden, self.widen, self.batch, self.lr, self.mu = mode, list(hidden), widen, batch, lr, mu
        self.trits, self.eta, self.gamma = trits, eta, gamma
        self.s_w, self.s_wb, self.s_v, self.s_vb, self.wd_w, self.wd_v, self.seed = s_w, s_wb, s_v, s_vb, wd_w, wd_v, seed


class SAM:
    """The four pathways of every motif. W[l], Vb[l] for l = 0 .. L-1; Wb[l], V[l] for l = 1 .. L-1 (index 0 is
    None: unused by the model). Vb[L-1] is the identity."""

    def __init__(self, cfg, n_in, n_out):
        self.c = c = cfg
        d = [n_in] + c.hidden + [n_out]
        L = len(d) - 1
        db = [None] + [h * c.widen for h in c.hidden] + [n_out]
        if c.mode != "sam":
            db = [None] + c.hidden + [n_out]
        self.d, self.db, self.L = d, db, L
        s = c.seed
        self.W = [uniform((d[l + 1], d[l]), math.sqrt(6.0 / d[l]), s, 10 + l) for l in range(L)]
        self.Wb = [None] + [uniform((db[l], db[l + 1]), math.sqrt(3.0 / db[l + 1]), s, 20 + l) for l in range(1, L)]
        self.V = [None] + [uniform((db[l], d[l]), math.sqrt(3.0 / d[l]), s, 30 + l) for l in range(1, L)]
        self.Vb = [uniform((d[l + 1], db[l + 1]), math.sqrt(3.0 / db[l + 1]), s, 40 + l) for l in range(L - 1)]
        if c.trits:
            self.W = [ternary((d[l + 1], d[l]), s, 10 + l) for l in range(L)]
            self.Wb = [None] + [ternary((db[l], db[l + 1]), s, 20 + l) for l in range(1, L)]
            self.V = [None] + [ternary((db[l], d[l]), s, 30 + l) for l in range(1, L)]
            self.Vb = [ternary((d[l + 1], db[l + 1]), s, 40 + l) for l in range(L - 1)]
        self.Vb.append(np.eye(n_out))
        if c.mode != "sam":
            self.V = [None] + [np.eye(d[l]) for l in range(1, L)]
            self.Vb = [np.eye(d[l + 1]) for l in range(L)]
        if c.mode == "bp":
            self.Wb = [None] + [self.W[l].T.copy() for l in range(1, L)]
        self.buf, self.st = {}, {}

    def forward(self, x):
        H, A = [None], [x]
        for l in range(self.L):
            h = mm(A[l], self.W[l].T)
            if self.c.trits:
                w = self.W[l]
                dens = float(int((w != 0.0).sum())) / float(w.size)
                h = h * math.sqrt((1.0 if l + 1 == self.L else 2.0) / (float(self.d[l]) * max(dens, 0.001)))
            H.append(h)
            A.append(h if l + 1 == self.L else np.maximum(h, 0.0))
        return H, A

    def readout(self, z, y):
        """per-sample error -dF/dz of the softmax cross-entropy, the mean loss and the correct count."""
        m = z.max(1)
        e = fmap(_libm.exp, z - m[:, None])
        s = rowsum(e)
        p = e / s[:, None]
        onehot = (np.arange(z.shape[1])[None, :] == y[:, None]).astype(F64)
        nll = fmap(_libm.log, s) + m - rowsum(z * onehot)
        loss = nll[0]
        for v in nll[1:]:
            loss = loss + v
        return onehot - p, loss / float(len(y)), int((z.argmax(1) == y).sum())

    def backward(self, H, err):
        Ab = [None] * (self.L + 1)
        Ab[self.L] = err
        for l in range(self.L - 1, 0, -1):
            hb = mm(Ab[l + 1], self.Wb[l].T)
            Ab[l] = hb if self.c.mode == "sam" else gate(H[l], hb)
        return Ab

    def drives(self, H, A, Ab):
        B = float(A[0].shape[0])
        L, dr = self.L, {}
        for l in range(L):
            up = mm(Ab[l + 1], self.Vb[l].T)
            if l + 1 < L:
                up = gate(H[l + 1], up)
            dr[("W", l)] = mm(up.T, A[l]) / B
        for l in range(1, L):
            dn = mm(A[l], self.V[l].T)
            if self.c.mode != "sam":
                dn = gate(H[l], dn)
            dr[("Wb", l)] = mm(dn.T, Ab[l + 1]) / B
            dr[("V", l)] = mm(Ab[l].T, A[l]) / B
        for l in range(L - 1):
            dr[("Vb", l)] = mm(A[l + 1].T, Ab[l + 1]) / B
        return dr

    def plastic(self):
        m, L = self.c.mode, self.L
        out = [("W", l) for l in range(L)]
        if m in ("sam", "kp"):
            out += [("Wb", l) for l in range(1, L)]
        if m == "sam":
            out += [("V", l) for l in range(1, L)] + [("Vb", l) for l in range(L - 1)]
        return out

    def rate(self, kind):
        c = self.c
        if self.c.mode == "kp":
            return {"W": (c.s_w, c.wd_w), "Wb": (c.s_w, c.wd_w)}[kind]
        k = float(c.widen)   # cross-stream rates per downstream width: wider is unstable at the same rate
        return {"W": (c.s_w, c.wd_w), "Wb": (c.s_wb, c.wd_w), "V": (c.s_v / k, c.wd_v), "Vb": (c.s_vb / k, c.wd_v)}[kind]

    def step(self, x, y):
        H, A = self.forward(x)
        err, loss, correct = self.readout(A[self.L], y)
        Ab = self.backward(H, err)
        dr = self.drives(H, A, Ab)
        c = self.c
        for key in self.plastic():
            kind, l = key
            P = getattr(self, kind)[l]
            if c.trits:
                if key not in self.st:
                    self.st[key] = TrainState(P.shape[0], P.shape[1], c.seed * 1000 + TRIT_SEED[kind] + l)
                w8 = P.astype(np.int8)
                apply_update(w8, self.st[key], to_grad(dr[key]), c.eta, c.gamma)
                getattr(self, kind)[l] = w8.astype(F64)
                continue
            s, wd = self.rate(kind)
            g = P * wd - dr[key] * s
            b = self.buf.get(key)
            b = g if b is None else b * c.mu + g
            self.buf[key] = b
            getattr(self, kind)[l] = P - b * c.lr
        if c.mode == "bp":
            self.Wb = [None] + [self.W[l].T.copy() for l in range(1, self.L)]
        return loss, correct

    def evaluate(self, x, y):
        _, A = self.forward(x)
        return int((A[self.L].argmax(1) == y).sum())

    def bp_cosines(self, x, y):
        """cosine between this model's drive on every W_l and the true negative gradient (backprop through the
        current W), on one batch."""
        H, A = self.forward(x)
        err, _, _ = self.readout(A[self.L], y)
        dr = self.drives(H, A, self.backward(H, err))
        g = err
        cos = [0.0] * self.L
        for l in range(self.L - 1, -1, -1):
            t = mm(g.T, A[l]) / float(len(y))
            a = dr[("W", l)]
            cos[l] = float((a * t).sum() / (np.sqrt((a * a).sum() * (t * t).sum()) + 1e-30))
            if l > 0:
                g = gate(H[l], mm(g, self.W[l]))
        return cos

    def mismatch(self):
        """|V_{l+1} - Vb_l^T| / |V_{l+1}| per interior splice (Frobenius): interstream alignment."""
        return [float(np.linalg.norm(self.V[l + 1] - self.Vb[l].T) / np.linalg.norm(self.V[l + 1]))
                for l in range(self.L - 1)]


def digits(seed=0, test_frac=0.33):
    """scikit-learn's 8x8 digits, pixels / 16, split as ebm/digits.py does."""
    from sklearn.datasets import load_digits

    X, y = load_digits(return_X_y=True)
    order = np.random.default_rng(seed).permutation(len(X))
    n_test = int(len(X) * test_frac)
    te, tr = order[:n_test], order[n_test:]
    x = X.astype(F64) / 16.0
    return x[tr], y[tr].astype(np.int64), x[te], y[te].astype(np.int64)


def train(cfg, xtr, ytr, xte, yte, epochs, log=print):
    net = SAM(cfg, xtr.shape[1], 10)
    B, N = cfg.batch, len(xtr)
    hist = []
    for ep in range(epochs):
        perm = np.argsort(-rand32((N,), cfg.seed, 1000 + ep), kind="stable")   # tern: topk(rand32(..), N)
        tot, cor, nb = 0.0, 0, 0
        for b in range(0, N - B + 1, B):
            idx = perm[b:b + B]
            loss, c = net.step(xtr[idx], ytr[idx])
            tot, cor, nb = tot + loss, cor + c, nb + 1
        te = net.evaluate(xte, yte)
        hist.append((tot / nb, cor / (nb * B), te / len(xte)))
        log(f"{cfg.mode} epoch {ep}: loss {tot / nb:.4f} train {cor / (nb * B):.4f} test {te / len(xte):.4f}")
    return net, hist
