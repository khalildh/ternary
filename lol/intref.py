"""Integer-only Library of Layers (Rahmani, McLeish et al. 2026, arXiv:2611.03526): the numpy spec of
examples/lol_int.tern, bit for bit (docs/lol.md, tests/test_lol.py).

A prelude and a coda of transformer blocks with full causal attention around a routed core: at routed depth d the
sequence is cut into windows of W tokens, shifted by delta_d = (d S) mod W, and a top-1 router picks for every window
one block (an "expert") from a library of L blocks shared by all depths. Inside a window the block's attention is
causal over that window only; the window's rows move by s <- s + alpha (block(s) - s), alpha the router's probability
of the chosen expert (the router's gradient path). The router of depth d reads, for window k > 0, the mean over the
windows j < k of their mean hidden state, and for window 0 the mean of a learned vector e_d and the first token's
hidden state. Loss-free load balancing (a per-expert bias used for the choice only), integer noise on the router
logits while training, depth-dependent FiLM (scale and bias after every norm), growing (the core starts 1 deep).

No floats anywhere:

    q8r(x)     per row: k = max(0, bitlen(max|x_r|) - 7), clamp(rshr(x_r, k), -127, 127): every product's input
    film(x)    a = q8r(x); v = rshr(a g + (b << 6), 6); clamp(v, -127, 127)       (g: Q6 gains, b: int8 units)
    attention  q, k, v = q8r(a Wq^T) ...; scores (q.k) << AS as Q16 logits; P = isoftmax (Q15); o = rshr(P v, 15)
    block      Delta = o Wo^T + q8r(relu(film(h1) W1^T)) W2^T,  h1 = x + o Wo^T
    head       z = film(s) Wout^T;  p = softmax((z - max z) << ZS)  (Q24)
    weights    every matrix ternary (packed trits), trained by the trit update (tern/intref_update.py) on its
               gradient fitted to 30 bits; gains, biases and e_d by P <- P - fit(G, step bits)

Gradients are (int64 tensor g, exponent e) pairs, value g 2^-e: a fixed-point scale (the Q of a probability, the
shift of a q8r) moves the exponent and leaves the integers alone; `fit` renormalizes a tensor to a bit budget
(exactly, by a shift); `gadd` aligns two exponents before adding. The power-of-two norms are differentiated a.e.
(their shift is locally constant). The router's input is not differentiated into the hidden states (stop-gradient,
as its choice); its weights, alpha and e_d are trained.
"""

import numpy as np

from tern.intref import iexp, rshr
from tern.intref_bwd import prng_key, rnd32
from tern.intref_update import TrainState, apply_update

I64 = np.int64
A23 = 2863311531
MASKED = -(1 << 61)
NOPS = 4                                    # copy, reverse, add1, rotate
OPS = ("copy", "reverse", "add1", "rotate")


# ------------------------------------------------------------------ integer helpers


def rand32(shape, seed, ctr):
    return rnd32(np.arange(int(np.prod(shape))), prng_key(seed, ctr)).reshape(shape).astype(I64)


def ternary(shape, seed, ctr):
    r = rand32(shape, seed, ctr)
    return ((r < A23 // 2).astype(I64) * 2 - (r < A23).astype(I64)).astype(np.int8)


def bitlen(v):
    """elementwise bit length of |v| (int64 arrays)."""
    v = np.abs(np.asarray(v, dtype=I64))
    if v.size == 0 or v.max() < (1 << 52):
        return np.frexp(v.astype(np.float64))[1].astype(I64)      # exact below 2^53
    n = np.zeros(v.shape, I64)
    while (v > 0).any():
        n += v > 0
        v = v >> 1
    return n


def mabs(t):
    return int(np.abs(t).max(initial=0))


def bl(x):
    return int(x).bit_length()


def q8r(x):
    """per row (last axis) int8: (y, k) with y = clamp(rshr(x, k), -127, 127), k (..., 1)."""
    k = np.maximum(0, bitlen(np.abs(x).max(axis=-1, keepdims=True)) - 7)
    return np.clip(rshr(x, k), -127, 127), k


def fit(g, e, bits):
    """(g, e) rescaled exactly by a power of two to max|g| of `bits` bits (0 stays 0)."""
    m = mabs(g)
    if m == 0:
        return g, e
    s = bl(m) - bits
    if s > 0:
        return rshr(g, s), e - s
    return g << (-s), e - s


def gadd(a, b):
    if a is None:
        return b
    if b is None:
        return a
    ga, ea = fit(*a, 40)
    gb, eb = fit(*b, 40)
    e = min(ea, eb)
    return rshr(ga, ea - e) + rshr(gb, eb - e), e


def q8r_bwd(G, e, k):
    """through y = rshr(x, k) per row: dx = dy 2^-k; rows aligned to the smallest k among rows with a gradient."""
    G, e = fit(G, e, 40)
    live = (G != 0).any(axis=-1, keepdims=True)
    if not live.any():
        return G, e
    kmin = int(np.where(live, k, 1 << 40).min())
    return rshr(G, np.maximum(k - kmin, 0)), e + kmin


def isoftmax(s, mask=None):
    """Q16 scores -> Q15 probabilities over the last axis (masked entries 0)."""
    if mask is not None:
        s = np.where(mask, s, MASKED)
    mx = s.max(axis=-1, keepdims=True)
    e = iexp(s - mx)
    if mask is not None:
        e = np.where(mask, e, 0)
    S = e.sum(axis=-1, keepdims=True)
    return ((e << 15) + S // 2) // S


def mm(a, b):
    """exact integer matmul; through float64 BLAS when every partial sum is below 2^53."""
    a, b = a.astype(I64), b.astype(I64)
    if mabs(a) * mabs(b) * a.shape[-1] < (1 << 53):
        return np.matmul(a.astype(np.float64), b.astype(np.float64)).astype(I64)
    return np.matmul(a, b)


# ------------------------------------------------------------------ the task


def batch(B, n, M, seed, ctr):
    """B sequences [OP a_1..a_n SEP b_1..b_n] of digits 0..M-1, b = op(a); tokens M.. are the ops, M + NOPS SEP.
    returns (input tokens (B, T), targets (B, T), loss mask (B, T), ops (B)) with T = 2 n + 1."""
    u = rand32((B, n + 1), seed, ctr)
    op = u[:, 0] % NOPS
    a = u[:, 1:] % M
    b = transform(a, op, M)
    seq = np.concatenate([(M + op)[:, None], a, np.full((B, 1), M + NOPS, I64), b], axis=1)
    T = 2 * n + 1
    mask = np.zeros((B, T), I64)
    mask[:, n + 1:] = 1
    return seq[:, :T], seq[:, 1:], mask, op


def transform(a, op, M):
    op = op[:, None]
    rev = a[:, ::-1]
    add1 = (a + 1) % M
    rot = np.roll(a, -1, axis=1)
    return np.where(op == 0, a, np.where(op == 1, rev, np.where(op == 2, add1, rot)))


# ------------------------------------------------------------------ model


class Config:
    def __init__(self, D=32, H=4, F=64, NP=1, NC=1, DEPTH=4, LIB=4, W=8, S=4, n=7, M=8, B=32, emb=256, AS=4,
                 ZS=9, RZ=8, noise=256, brate=32, eta=20000, gamma=100, gstep=1, estep=3, grow=0, fixed=0, falpha=32768, seed=1):
        self.D, self.H, self.F, self.NP, self.NC, self.DEPTH, self.LIB = D, H, F, NP, NC, DEPTH, LIB
        self.W, self.S, self.n, self.M, self.B, self.emb, self.AS, self.ZS, self.RZ = W, S, n, M, B, emb, AS, ZS, RZ
        self.noise, self.brate, self.eta, self.gamma = noise, brate, eta, gamma
        self.gstep, self.estep, self.grow, self.fixed, self.seed = gstep, estep, grow, fixed, seed
        self.falpha = falpha
        self.V = M + NOPS + 1
        self.T = 2 * n + 1

    def nblocks(self):
        return self.NP + self.LIB + self.NC

    def nslots(self):
        return self.NP + self.DEPTH + self.NC + 1


MATS = ("q", "k", "v", "o", "1", "2")


class IntLoL:
    """Parameters: trit matrices (list `W`, each with a TrainState), FiLM gains G (slots, 2, D) Q6 and biases Bf
    (slots, 2, D), the depth vectors e (DEPTH, D), the balancing bias (LIB) Q15."""

    def __init__(self, c):
        self.c = c
        s, D, F = c.seed, c.D, c.F
        self.W, self.names = [], []

        def mat(name, r, cols):
            i = len(self.W)
            self.W.append(ternary((r, cols), s, 10 + i))
            self.names.append(name)
            return i

        self.iE = mat("embed", c.V, D)
        self.iP = mat("pos", c.T, D)
        self.iO = mat("out", c.V, D)
        self.blk = []
        for b in range(c.nblocks()):
            shapes = ((D, D), (D, D), (D, D), (D, D), (F, D), (D, F))
            self.blk.append([mat(f"b{b}.{m}", *sh) for m, sh in zip(MATS, shapes)])
        self.rtr = [mat(f"router{d}", c.LIB, D) for d in range(c.DEPTH)]
        self.st = [TrainState(w.shape[0], w.shape[1], s * 1000 + i) for i, w in enumerate(self.W)]
        ns = c.nslots()
        self.G = np.full((ns, 2, D), 64, I64)
        self.Bf = np.zeros((ns, 2, D), I64)
        self.e = (rand32((c.DEPTH, D), s, 7) >> 23) - 256
        self.bias = np.zeros(c.LIB, I64)
        self.t = 0

    def w(self, i):
        return self.W[i].astype(I64)

    def depth(self):
        c = self.c
        if c.grow == 0 or self.t >= c.grow:
            return c.DEPTH
        return min(c.DEPTH, 1 + (c.DEPTH - 1) * self.t // c.grow)

    # -------------------------------------------------------------- forward pieces

    def film_fwd(self, x, slot, which):
        a, k = q8r(x)
        v = rshr(a * self.G[slot, which] + (self.Bf[slot, which] << 6), 6)
        return np.clip(v, -127, 127), (a, k, v, slot, which)

    def attn_fwd(self, blk, slot, x, valid):
        c = self.c
        nw, W, D = x.shape
        H, hd = c.H, D // c.H
        a, ca = self.film_fwd(x, slot, 0)
        q, kq = q8r(mm(a, self.w(blk[0]).T))
        k, kk = q8r(mm(a, self.w(blk[1]).T))
        v, kv = q8r(mm(a, self.w(blk[2]).T))
        hs = lambda t: t.reshape(nw, W, H, hd).transpose(0, 2, 1, 3)
        qh, kh, vh = hs(q), hs(k), hs(v)
        sc = mm(qh, kh.transpose(0, 1, 3, 2)) << c.AS
        i = np.arange(W)
        mask = (i[None, :] <= i[:, None])[None, None] & (valid[:, None, None, :] | (i[None, :] == i[:, None]))
        P = isoftmax(sc, mask)
        o = rshr(mm(P, vh), 15).transpose(0, 2, 1, 3).reshape(nw, W, D)
        out = mm(o, self.w(blk[3]).T)
        return out, (ca, a, q, kq, k, kk, v, kv, qh, kh, vh, P, o)

    def mlp_fwd(self, blk, slot, h1):
        bb, cb = self.film_fwd(h1, slot, 1)
        z = mm(bb, self.w(blk[4]).T)
        u, ku = q8r(np.maximum(z, 0))
        return mm(u, self.w(blk[5]).T), (cb, bb, z, u, ku)

    def block_fwd(self, b, slot, x, valid):
        blk = self.blk[b]
        att, ca = self.attn_fwd(blk, slot, x, valid)
        m, cm = self.mlp_fwd(blk, slot, x + att)
        return att + m, (b, slot, ca, cm)

    # -------------------------------------------------------------- backward pieces

    def gw(self, i, G, x):
        """accumulate matrix i's gradient G^T x (G fitted, exponent e)."""
        g, e = G
        D = g.shape[-1]
        self.grads[i] = gadd(self.grads.get(i), (mm(g.reshape(-1, D).T, x.reshape(-1, x.shape[-1])), e))

    def film_bwd(self, G, cache):
        a, k, v, slot, which = cache
        g, e = fit(*G, 40)
        gu = np.where(np.abs(v) <= 127, g, 0)
        D = g.shape[-1]
        key = (slot, which)
        dg = (gu * a).reshape(-1, D).sum(0)
        db = gu.reshape(-1, D).sum(0)
        self.ggain[key] = gadd(self.ggain.get(key), (dg, e + 6))
        self.gbias[key] = gadd(self.gbias.get(key), (db, e))
        return q8r_bwd(gu * self.G[slot, which], e + 6, k)

    def lin_bwd(self, i, G, x, k):
        """y = q8r(x W_i^T) with the q8r shift k (None: no q8r): G for y -> (G for x, accumulated dW_i)."""
        if k is not None:
            G = q8r_bwd(*G, k)
        g, e = fit(*G, 30)
        self.gw(i, (g, e), x)
        return mm(g, self.w(i)), e

    def attn_bwd(self, blk, G, cache):
        c = self.c
        ca, a, q, kq, k, kk, v, kv, qh, kh, vh, P, o = cache
        nw, W, D = a.shape
        H, hd = c.H, D // c.H
        hs = lambda t: t.reshape(nw, W, H, hd).transpose(0, 2, 1, 3)
        un = lambda t: t.transpose(0, 2, 1, 3).reshape(nw, W, D)
        g, e = fit(*G, 30)
        self.gw(blk[3], (g, e), o)
        go, eo = fit(mm(g, self.w(blk[3])), e, 28)
        goh = hs(go)
        dv = (un(mm(P.transpose(0, 1, 3, 2), goh)), eo + 15)
        dP, ep = fit(mm(goh, vh.transpose(0, 1, 3, 2)), eo, 28)
        X = P * ((dP << 15) - (P * dP).sum(-1, keepdims=True))
        ds, es = fit(X, ep + 30 + 16 - c.AS, 28)
        dq = (un(mm(ds, kh)), es)
        dk = (un(mm(ds.transpose(0, 1, 3, 2), qh)), es)
        Ga = None
        for i, Gt, kt in ((blk[0], dq, kq), (blk[1], dk, kk), (blk[2], dv, kv)):
            Ga = gadd(Ga, self.lin_bwd(i, Gt, a, kt))
        return self.film_bwd(Ga, ca)

    def mlp_bwd(self, blk, G, cache):
        cb, bb, z, u, ku = cache
        gu = self.lin_bwd(blk[5], G, u, None)
        gr = q8r_bwd(*gu, ku)
        gz = (np.where(z > 0, gr[0], 0), gr[1])
        return self.film_bwd(self.lin_bwd(blk[4], gz, bb, None), cb)

    def block_bwd(self, G, cache):
        """G for Delta -> the block's own contribution to G for x (the identity path excluded)."""
        b, slot, ca, cm = cache
        blk = self.blk[b]
        gm = self.mlp_bwd(blk, G, cm)
        gh1 = gadd(G, gm)
        return gadd(gm, self.attn_bwd(blk, gh1, ca))

    # -------------------------------------------------------------- the model

    def windows(self, d):
        """depth d's windows: idx (K, W) row offsets within a sequence (-1: padding), valid (K, W), counts (K)."""
        c = self.c
        delta = (d * c.S) % c.W
        K = (c.T - 1 + delta) // c.W + 1
        pos = np.arange(K * c.W).reshape(K, c.W) - delta
        valid = (pos >= 0) & (pos < c.T)
        return pos, valid, K

    def forward(self, tok, train=False, force=None):
        c = self.c
        B, T = tok.shape
        N, D = B * T, c.D
        s = (self.w(self.iE)[tok.reshape(-1)] + np.tile(self.w(self.iP), (B, 1))) * c.emb
        tape = {"tok": tok, "pre": [], "core": [], "post": []}
        ones = np.ones((B, T), bool)
        for b in range(c.NP):
            dl, cache = self.block_fwd(b, b, s.reshape(B, T, D), ones)
            s = s + dl.reshape(N, D)
            tape["pre"].append(cache)
        sels = []
        for d in range(self.depth()):
            pos, valid, K = self.windows(d)
            idx = np.where(valid[None], np.arange(B)[:, None, None] * T + pos[None], N)       # (B, K, W)
            ext = np.concatenate([s, np.zeros((1, D), I64)])
            cnt = valid.sum(1)
            mu = ext[idx].sum(2) // cnt[None, :, None]                                       # (B, K, D)
            r = np.zeros((B, K, D), I64)
            r[:, 0] = (self.e[d][None] + s[np.arange(B) * T]) // 2
            cum = np.cumsum(mu, axis=1)
            r[:, 1:] = cum[:, :-1] // np.arange(1, K)[None, :, None]
            rq, kr = q8r(r)
            z = mm(rq, self.w(self.rtr[d]).T)
            if train and c.noise:
                u1 = rand32((B, K, c.LIB), c.seed, 5000000 + 100 * self.t + 2 * d)
                u2 = rand32((B, K, c.LIB), c.seed, 5000001 + 100 * self.t + 2 * d)
                z = z + rshr((u1 - u2) * c.noise, 32)
            A = isoftmax(z << c.RZ)
            if force is not None:
                sel = np.full((B, K), force[d], I64)
            elif c.fixed:
                sel = np.full((B, K), d % c.LIB, I64)
            else:
                sel = np.argmax(A + self.bias, axis=-1)
            alpha = np.take_along_axis(A, sel[..., None], -1)[..., 0]
            if c.fixed:
                alpha = np.full((B, K), c.falpha, I64)        # a plain stack: no router, a constant alpha (Q15)
            sels.append(sel)
            upd = np.zeros((N + 1, D), I64)
            exps = []
            for m in range(c.LIB):
                ws = np.nonzero(sel.reshape(-1) == m)[0]
                if len(ws) == 0:
                    continue
                rows = idx.reshape(B * K, c.W)[ws]
                dl, cache = self.block_fwd(c.NP + m, c.NP + d, ext[rows], valid[ws % K])
                np.add.at(upd, rows.reshape(-1), rshr(alpha.reshape(-1)[ws][:, None, None] * dl, 15).reshape(-1, D))
                exps.append((m, ws, rows, dl, cache))
            s = s + upd[:N]
            tape["core"].append((d, K, idx, rq, kr, A, sel, alpha, exps))
        for j in range(c.NC):
            b = c.NP + c.LIB + j
            dl, cache = self.block_fwd(b, c.NP + c.DEPTH + j, s.reshape(B, T, D), ones)
            s = s + dl.reshape(N, D)
            tape["post"].append(cache)
        h, ch = self.film_fwd(s, c.nslots() - 1, 0)
        logits = mm(h, self.w(self.iO).T)
        tape["head"] = (h, ch)
        return logits, sels, tape

    def readout(self, z, tgt, mask):
        """(G for z (Q24 probabilities minus one-hot, masked), correct, sum of p[target] Q24, count)."""
        c = self.c
        l = (z - z.max(1, keepdims=True)) << c.ZS
        e = iexp(l)
        S = e.sum(1, keepdims=True)
        p = ((e << 24) + S // 2) // S
        onehot = (np.arange(c.V)[None, :] == tgt[:, None]).astype(I64)
        m = mask[:, None]
        G = (p - (onehot << 24)) * m
        correct = int(((z.argmax(1) == tgt) * mask).sum())
        pt = int((np.take_along_axis(p, tgt[:, None], 1)[:, 0] * mask).sum())
        return G, correct, pt, int(mask.sum())

    def backward(self, tape, G):
        c = self.c
        tok = tape["tok"]
        B, T = tok.shape
        N, D = B * T, c.D
        self.grads, self.ggain, self.gbias, ge = {}, {}, {}, [None] * c.DEPTH
        h, ch = tape["head"]
        gs = self.film_bwd(self.lin_bwd(self.iO, G, h, None), ch)
        for cache in reversed(tape["post"]):
            gb = self.block_bwd((gs[0].reshape(B, T, D), gs[1]), cache)
            gs = gadd(gs, (gb[0].reshape(N, D), gb[1]))
        for d, K, idx, rq, kr, A, sel, alpha, exps in reversed(tape["core"]):
            gext = np.concatenate([gs[0], np.zeros((1, D), I64)])
            acc = None
            dalpha = np.zeros(B * K, I64)
            dmax = max(mabs(dl) for _, _, _, dl, _ in exps)
            ab = min(28, 60 - bl(dmax) - bl(c.W * D))
            g40, e40 = fit(gext, gs[1], 40)
            gab, eab = fit(gext, gs[1], ab)
            for m, ws, rows, dl, cache in exps:
                dalpha[ws] = (gab[rows] * dl).sum((1, 2))
                gd = (g40[rows] * alpha.reshape(-1)[ws][:, None, None], e40 + 15)
                gx = self.block_bwd(gd, cache)
                full = np.zeros((N + 1, D), I64)
                np.add.at(full, rows.reshape(-1), gx[0].reshape(-1, D))
                acc = gadd(acc, (full, gx[1]))
            gs = gadd(gs, (acc[0][:N], acc[1]))
            if c.fixed:
                continue
            # the router: alpha = A[sel] (Q15) of softmax(z << RZ) (Q16)
            da, ea = fit(dalpha, eab, 24)
            oh = (np.arange(c.LIB)[None, None, :] == sel[..., None]).astype(I64)
            dz = da.reshape(B, K, 1) * alpha[..., None] * ((oh << 15) - A)
            gz = (dz, ea + 30 + 16 - c.RZ)
            gr = self.lin_bwd(self.rtr[d], gz, rq, None)
            gr = q8r_bwd(*gr, kr)
            ge[d] = (gr[0][:, 0].sum(0), gr[1] + 1)
        for b in reversed(range(c.NP)):
            gb = self.block_bwd((gs[0].reshape(B, T, D), gs[1]), tape["pre"][b])
            gs = gadd(gs, (gb[0].reshape(N, D), gb[1]))
        g, e = fit(*gs, 30)
        onehot = (np.arange(c.V)[None, :] == tok.reshape(-1)[:, None]).astype(I64)
        self.grads[self.iE] = (mm(onehot.T, g), e)
        self.grads[self.iP] = (g.reshape(B, T, D).sum(0), e)
        return ge

    def step(self, tok, tgt, mask):
        c = self.c
        B, T = tok.shape
        z, sels, tape = self.forward(tok, train=True)
        G, correct, pt, cnt = self.readout(z, tgt.reshape(-1), mask.reshape(-1))
        ge = self.backward(tape, (G, 40 - c.ZS))
        for i in range(len(self.W)):
            if i in self.grads:
                g, _ = fit(*self.grads[i], 30)
                apply_update(self.W[i], self.st[i], g, c.eta, c.gamma)
        for (slot, which), (g, e) in sorted(self.ggain.items()):
            g, _ = fit(g, e, c.gstep)
            self.G[slot, which] = np.clip(self.G[slot, which] - g, -511, 511)
        for (slot, which), (g, e) in sorted(self.gbias.items()):
            g, _ = fit(g, e, c.gstep)
            self.Bf[slot, which] = np.clip(self.Bf[slot, which] - g, -1024, 1024)
        for d in range(c.DEPTH):
            if ge[d] is not None:
                g, _ = fit(*ge[d], c.estep)
                self.e[d] = self.e[d] - g
        load = np.zeros(c.LIB, I64)
        for sel in sels:
            load += np.bincount(sel.reshape(-1), minlength=c.LIB)
        if not c.fixed:
            self.bias = self.bias + c.brate * np.sign(load.sum() - c.LIB * load)
        self.t += 1
        return correct, pt, cnt

    def evaluate(self, tok, tgt, mask, force=None):
        z, sels, _ = self.forward(tok, force=force)
        _, correct, pt, cnt = self.readout(z, tgt.reshape(-1), mask.reshape(-1))
        return correct, pt, cnt, z.reshape(tok.shape[0], tok.shape[1], -1).argmax(-1), sels


# ------------------------------------------------------------------ the run (the lines examples/lol_int.tern prints)


def fmt_list(v):
    return "[" + ", ".join(str(int(x)) for x in v) + "]"


def run(c, steps, every, neval=4, log=print):
    net = IntLoL(c)
    log(f"lol_int: D {c.D} H {c.H} F {c.F} prelude {c.NP} core {c.DEPTH} library {c.LIB} coda {c.NC} "
        f"W {c.W} S {c.S} T {c.T} V {c.V} B {c.B} fixed {c.fixed} falpha {c.falpha}")
    ev = [batch(c.B, c.n, c.M, c.seed, 9000000 + i) for i in range(neval)]
    cor = pts = cnt = 0
    for t in range(steps):
        tok, tgt, mask, _ = batch(c.B, c.n, c.M, c.seed, 1000 + t)
        a, p, n = net.step(tok, tgt, mask)
        cor, pts, cnt = cor + a, pts + p, cnt + n
        if (t + 1) % every == 0:
            ec = ep = en = 0
            for tok, tgt, mask, _ in ev:
                a, p, n, _, _ = net.evaluate(tok, tgt, mask)
                ec, ep, en = ec + a, ep + p, en + n
            log(f"step {t + 1}: depth {net.depth()} train acc {cor * 1000 // cnt} p {pts * 1000 // (cnt << 24)} "
                f"eval acc {ec * 1000 // en} p {ep * 1000 // (en << 24)} bias {fmt_list(net.bias)}")
            cor = pts = cnt = 0
    report(net, ev, log)
    return net


def report(net, ev, log=print):
    """expert use per depth, each op's mode path (the last window's expert at every depth), and forcing."""
    c = net.c
    D = net.depth()
    use = np.zeros((D, c.LIB), I64)
    paths = {}
    for tok, tgt, mask, op in ev:
        _, _, _, _, sels = net.evaluate(tok, tgt, mask)
        for d in range(D):
            use[d] += np.bincount(sels[d].reshape(-1), minlength=c.LIB)
        last = np.stack([s[:, -1] for s in sels], 1)
        for b in range(len(op)):
            key = (int(op[b]), tuple(int(x) for x in last[b]))
            paths[key] = paths.get(key, 0) + 1
    for d in range(D):
        log(f"use depth {d}: {fmt_list(use[d])}")
    modes = []
    for o in range(NOPS):
        tot = sum(v for (oo, _), v in paths.items() if oo == o)
        best = max(sorted(paths.items()), key=lambda kv: kv[1] if kv[0][0] == o else -1)
        modes.append(best[0][1])
        log(f"op {OPS[o]}: mode path {fmt_list(best[0][1])} share {best[1] * 1000 // max(1, tot)}")
    # forcing op f's mode path on every window: per prompt op, the answer accuracy against the prompt's op and
    # against op f's transform
    for f in range(NOPS):
        own = np.zeros(NOPS, I64)
        fol = np.zeros(NOPS, I64)
        tot = np.zeros(NOPS, I64)
        for tok, tgt, mask, op in ev:
            _, _, _, pred, _ = net.evaluate(tok, tgt, mask, force=modes[f])
            a = tok[:, 1:c.n + 1]
            want_f = transform(a, np.full(len(op), f, I64), c.M)
            ans = pred[:, c.n + 1:2 * c.n + 1]
            for o in range(NOPS):
                rows = op == o
                own[o] += int((ans[rows] == tgt[rows][:, c.n + 1:2 * c.n + 1]).sum())
                fol[o] += int((ans[rows] == want_f[rows]).sum())
                tot[o] += int(rows.sum()) * c.n
        log(f"force {OPS[f]}: own {fmt_list(own * 1000 // np.maximum(tot, 1))} "
            f"follows {fmt_list(fol * 1000 // np.maximum(tot, 1))}")


if __name__ == "__main__":
    import sys

    kw = {}
    steps, every = 1500, 250
    for a in sys.argv[1:]:
        k, v = a.split("=")
        if k == "steps":
            steps = int(v)
        elif k == "every":
            every = int(v)
        else:
            kw[k] = int(v)
    run(Config(**kw), steps, every)
