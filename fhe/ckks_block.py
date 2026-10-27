"""One integer-hybrid block, decoded under CKKS (OpenFHE): docs/fhe_block.md.

A decode step of block 0: the new token's residual x (encrypted) and the K / V cache of the earlier positions
(encrypted; computed here in plaintext, as earlier encrypted steps would have) in, the block's output x' (encrypted)
out, decrypted and compared with the float reference fhe/ref.py (raw K / V). Every stage can be decrypted against
the reference (--trace) to see where error enters.

Layout (S = 2048 slots, zero padded): a vector of D at slots 0..D-1; the cache at t D + c (t < T); scores at
t D + h dh. Plaintext matrices are applied by their nonzero generalized diagonals (y = sum_d diag_d . rot(x, d)),
baby-step / giant-step. Folded into the plaintext matrices: the norm gains, RoPE (the position is public), 1 / sqrt(dh),
sqrt(D0) and the codes' expansion (p_x (x) p_y as two 1600 x 192 matrices). Nonlinearities: Chebyshev series
(OpenFHE EvalChebyshevFunction) for 1 / sqrt and 1 / x on fixed intervals, exp; softmax as exp(s / 8) normalized,
then three rounds of p <- p^2 / sum p^2 (each sum in [1/8, 1]: a narrow interval for the reciprocal).

Python, not tern: OpenFHE is a C++ library with Python bindings, and tern's FFI is C only. It runs in its own Python
3.10 environment (the openfhe wheel is built for 3.10): uv venv -p 3.10 VENV && uv pip install openfhe numpy.

    PYTHONPATH=. VENV/bin/python -m fhe.ckks_block runs/kv-base/step_00489 [--trace]
"""

import argparse
import math
import time
from collections import defaultdict, deque

import numpy as np
import openfhe as o

from fhe import ref as F

S = 2048
CHEB_DEPTH = [(5, 4), (13, 5), (27, 6), (59, 7), (119, 8), (247, 9)]     # (OpenFHE's, measured)


def cheb_depth(deg):
    return next(d for m, d in CHEB_DEPTH if deg <= m)


class HE:
    """The CKKS context: N = 2^16, two-iteration bootstrapping (precision ~2^-17) leaving `after` levels."""

    def __init__(self, after=10, scale=50, first=59, dnum=3, budget=(4, 4), secure=False, ring=1 << 16, tech="FLEXIBLEAUTO", dtype="REAL"):
        p = o.CCParamsCKKSRNS()
        p.SetSecretKeyDist(o.SecretKeyDist.UNIFORM_TERNARY)
        if secure:
            p.SetSecurityLevel(o.SecurityLevel.HEStd_128_classic)
        else:
            p.SetSecurityLevel(o.SecurityLevel.HEStd_NotSet)
            p.SetRingDim(ring)
        p.SetScalingModSize(scale)
        p.SetFirstModSize(first)
        p.SetScalingTechnique(getattr(o.ScalingTechnique, tech))
        p.SetNumLargeDigits(dnum)
        self.depth = after + o.FHECKKSRNS.GetBootstrapDepth(list(budget), o.SecretKeyDist.UNIFORM_TERNARY)
        p.SetMultiplicativeDepth(self.depth)
        p.SetBatchSize(S)
        p.SetCKKSDataType(getattr(o.CKKSDataType, dtype))
        cc = o.GenCryptoContext(p)
        for f in (o.PKESchemeFeature.PKE, o.PKESchemeFeature.KEYSWITCH, o.PKESchemeFeature.LEVELEDSHE,
                  o.PKESchemeFeature.ADVANCEDSHE, o.PKESchemeFeature.FHE):
            cc.Enable(f)
        t = time.time()
        cc.EvalBootstrapSetup(list(budget), [0, 0], S)
        self.k = cc.KeyGen()
        cc.EvalMultKeyGen(self.k.secretKey)
        cc.EvalBootstrapKeyGen(self.k.secretKey, S)
        self.steps = [1, 2, 4, 8, 16, 32, -1, -2, -4, -8, -16, -32, 64, 128, 256, 512, 1024]
        cc.EvalRotateKeyGen(self.k.secretKey, self.steps)
        self.cc, self.N = cc, cc.GetRingDimension()
        # The trace onto the sparse subring: a sparse bootstrap's output carries noise outside it (S of N/2 slots: the
        # message repeats N / 2S times), invisible to decryption but folded into the slots by a ciphertext product
        # (b * b: 4e-4 against 6e-6). Averaging the N / 2S automorphic copies (X -> X^(5^(S 2^i))) removes it.
        self.trace_idx = [pow(5, S << i, 2 * self.N) for i in range(int(math.log2(self.N // 2 // S)))]
        if self.trace_idx:
            cc.InsertEvalAutomorphismKey(cc.EvalAutomorphismKeyGen(self.k.secretKey, self.trace_idx),
                                         self.k.secretKey.GetKeyTag())
        self.amap = cc.GetEvalAutomorphismKeyMap(self.k.secretKey.GetKeyTag())
        self.keygen_s = time.time() - t
        self.paths = self._paths()
        self.stats = defaultdict(float)
        self.boots = 0
        self.check = False

    def _paths(self):
        """The shortest sequence of keyed rotations for every amount mod S (a BFS over the key set)."""
        prev = {0: None}
        q = deque([0])
        while q:
            a = q.popleft()
            for s in self.steps:
                b = (a + s) % S
                if b not in prev:
                    prev[b] = (a, s)
                    q.append(b)
        out = {}
        for k in range(S):
            seq, a = [], k
            while prev[a] is not None:
                a, s = prev[a]
                seq.append(s)
            out[k] = seq
        return out

    # -- client side
    def enc(self, v):
        x = np.zeros(S)
        x[:len(v)] = v
        return self.cc.Encrypt(self.k.publicKey, self.cc.MakeCKKSPackedPlaintext(list(x)))

    def dec(self, c, n=S):
        r = self.cc.Decrypt(c, self.k.secretKey)
        r.SetLength(S)
        return np.array(r.GetRealPackedValue())[:n]

    # -- server side
    def left(self, c):
        return self.depth - c.GetLevel()

    def pt(self, v, c):
        x = np.zeros(S)
        x[:len(v)] = v
        return self.cc.MakeCKKSPackedPlaintext(list(x), 1, c.GetLevel())

    def rot(self, c, k):
        t = time.time()
        for s in self.paths[k % S]:
            c = self.cc.EvalRotate(c, s)
        self.stats["rotations"] += len(self.paths[k % S])
        self.stats["rot_s"] += time.time() - t
        return c

    def mulp(self, c, v):
        return self.cc.EvalMult(c, self.pt(v, c))

    def addp(self, c, v):
        return self.cc.EvalAdd(c, self.pt(v, c))

    def mul(self, a, b):
        return self.cc.EvalMult(a, b)

    def add(self, a, b):
        return self.cc.EvalAdd(a, b)

    def ensure(self, c, need, scale=None):
        """Bootstrap c if fewer than `need` + 2 levels are left (two iterations: |error| ~ 6e-6, the same for values up to
        64 at least, so no rescaling around it; `scale`: the values' expected bound, documentation only), then trace it
        onto the sparse subring (one level)."""
        if self.left(c) >= need + 2:     # (two kept: a bootstrap needs 2 levels left)
            return c
        t = time.time()
        before = self.dec(c) if self.check else None
        lv = self.left(c)
        c = self.cc.EvalBootstrap(c, 2, 12)
        if self.trace_idx:
            for i in self.trace_idx:
                c = self.cc.EvalAdd(c, self.cc.EvalAutomorphism(c, i, self.amap))
            c = self.cc.EvalMult(c, 1.0 / (1 << len(self.trace_idx)))
        if self.check:
            print(f"    bootstrap: {lv} levels left before, error {np.abs(self.dec(c) - before).max():.3g}"
                  f" (max |.| {np.abs(before).max():.3g})", flush=True)
        self.boots += 1
        self.stats["boot_s"] += time.time() - t
        assert self.left(c) >= need + 1, (self.left(c), need)
        return c

    def rotsum(self, c, steps):
        for s in steps:
            c = self.add(c, self.rot(c, s))
        return c

    def matvec(self, c, M, row0=0, n1=16):
        """y = M x (M: m x n, applied to x at slots 0..n-1; y at slots row0..row0+m-1), one level."""
        t = time.time()
        m, n = M.shape
        diags = defaultdict(lambda: np.zeros(S))
        js, cs = np.nonzero(M)
        for j, col in zip(js, cs):
            r = row0 + j
            diags[(col - r) % S][r] = M[j, col]
        by_g = defaultdict(list)
        for d in diags:
            by_g[d // n1].append(d)
        babies = {0: c}
        cur = c
        for b in range(1, n1):
            if any(d % n1 == b for d in diags):
                while max(babies) < b:
                    cur = self.rot(cur, 1)
                    babies[max(babies) + 1] = cur
        acc = None
        for g, ds in sorted(by_g.items()):
            inner = None
            for d in ds:
                b = d % n1
                diag = np.roll(diags[d], g * n1)          # pre-rotated by -g n1
                term = self.mulp(babies[b], diag)
                inner = term if inner is None else self.add(inner, term)
            if g:
                inner = self.rot(inner, g * n1)
            acc = inner if acc is None else self.add(acc, inner)
        self.stats["matvec_s"] += time.time() - t
        self.stats["diagonals"] += len(diags)
        return acc

    def cheb(self, c, f, a, b, deg):
        t = time.time()
        r = self.cc.EvalChebyshevFunction(f, c, a, b, deg)
        self.stats["poly_s"] += time.time() - t
        return r


def masks(D, T, H, dh):
    base = np.zeros(S)
    t0 = np.zeros(S)
    for t in range(T):
        for h in range(H):
            base[t * D + h * dh] = 1.0
    for h in range(H):
        t0[h * dh] = 1.0
    return base, t0


def step(he, cfg, W, x, Kc, Vc, t, trace=None):
    """The encrypted block on x (ciphertext of the token at position t) with the caches Kc, Vc (ciphertexts of the
    positions < t in the cache layout): the ciphertext of x'."""
    D, H, dh, F_, D0 = cfg.D, cfg.H, cfg.DH, cfg.F, W["D0"]
    T = t + 1
    tr = trace or (lambda *a: None)
    deg = 59
    dp = cheb_depth(deg)

    # RMSNorm: ms = sum x^2 / D0 + eps at slot 0, broadcast, 1 / sqrt by Chebyshev (the gain is in the matrices)
    x = he.ensure(x, 2)
    sq = he.rotsum(he.mul(x, x), [1, 2, 4, 8, 16, 32, 64, 128])
    e0 = np.zeros(S)
    e0[0] = 1.0 / D0
    ms = he.addp(he.mulp(sq, e0), np.eye(1, S, 0)[0] * 1e-5)
    ms = he.rotsum(ms, [-1, -2, -4, -8, -16, -32, -64, -128, -256, -512, -1024])
    tr("mean square", ms, 1)
    ms = he.ensure(ms, dp, 0.01)
    r = he.cheb(ms, lambda v: 1.0 / math.sqrt(v), 0.0004, 0.012, deg)
    tr("1/rms", r, 1)
    x = he.ensure(x, 1)
    r = he.ensure(r, 1, 32.0)
    h = he.mul(x, r)
    tr("h", h, D)

    # q (with RoPE and 1 / sqrt(dh)), the new k and v placed at row t in the cache layout
    A = W["qkv"] * W["ga"][None, :]
    R = F.rope_mat(cfg, t)
    h = he.ensure(h, 1, 4.0)
    q = he.matvec(h, R @ A[:D] / math.sqrt(dh))
    kn = he.matvec(h, R @ A[D:2 * D], row0=t * D)
    vn = he.matvec(h, A[2 * D:], row0=t * D)
    K, V = he.add(Kc, kn), he.add(Vc, vn)
    tr("q", q, D)
    tr("K", K, T * D)

    # scores at t D + h dh: q tiled over the positions, times K, summed within each head's dh slots
    qt = he.rotsum(q, [-D * (1 << i) for i in range(int(math.ceil(math.log2(T))))])
    qt, K = he.ensure(qt, 1, 4.0), he.ensure(K, 1, 4.0)
    e = he.mul(qt, K)
    s16 = he.rotsum(e, [1, 2, 4, 8])
    s32 = he.add(s16, he.rot(s16, 16))
    sc = he.add(s32, he.rot(s16, 32)) if dh == 48 else s32
    assert dh in (32, 48)
    base, t0 = masks(D, T, H, dh)
    sc = he.ensure(sc, 1, 16.0)
    sc = he.mulp(sc, base / 8.0)                        # s / 8
    tr("scores / 8", sc, T * D)

    def head_sum(c):
        """the sum over the positions at every position's base slots (per head)"""
        c = he.rotsum(c, [D * (1 << i) for i in range(int(math.ceil(math.log2(T))))])
        c = he.ensure(c, 1, 16.0)
        c = he.mulp(c, t0)
        return he.rotsum(c, [-D * (1 << i) for i in range(int(math.ceil(math.log2(T))))])

    sc = he.ensure(sc, dp + 1, 4.0)
    z = he.mulp(he.cheb(sc, math.exp, -2.0, 2.5, deg), base)
    tr("exp(s / 8)", z, T * D)
    tot = he.addp(head_sum(z), 50.0 * (1 - base))       # (off the base slots: inside the interval)
    tot = he.ensure(tot, dp, 128.0)
    inv = he.cheb(tot, lambda v: 1.0 / v, 0.8, 120.0, deg)
    z, inv = he.ensure(z, 1, 8.0), he.ensure(inv, 1, 2.0)
    p = he.mul(z, inv)
    tr("sum exp", tot, T * D)
    tr("1 / sum exp", inv, T * D)
    tr("p (normalized once)", p, T * D)
    for i in range(3):
        p = he.ensure(p, 2, 2.0)
        p2 = he.mul(p, p)
        tot = he.addp(head_sum(p2), 0.5 * (1 - base))
        tot = he.ensure(tot, dp, 2.0)
        inv = he.cheb(tot, lambda v: 1.0 / v, 0.07, 1.3, deg)
        p2, inv = he.ensure(p2, 1, 2.0), he.ensure(inv, 1, 16.0)
        p = he.mul(p2, inv)
        tr(f"p (round {i + 1})", p, T * D)

    # p broadcast over each head's dh slots, times V, summed over the positions, masked to 0..D-1
    b16 = he.rotsum(p, [-1, -2, -4, -8])
    b = he.add(he.add(b16, he.rot(b16, -16)), he.rot(b16, -32)) if dh == 48 else he.add(b16, he.rot(b16, -16))
    b, V = he.ensure(b, 1, 2.0), he.ensure(V, 1, 4.0)
    pv = he.rotsum(he.mul(b, V), [D * (1 << i) for i in range(int(math.ceil(math.log2(T))))])
    pv = he.ensure(pv, 1, 4.0)
    att = he.mulp(pv, np.r_[np.ones(D), np.zeros(S - D)])
    tr("attention out", att, D)
    att = he.ensure(att, 1, 4.0)
    x = he.ensure(x, 1, 4.0)
    xm = he.add(x, he.matvec(att, W["o"]))
    tr("xm", xm, D)

    # the triadic FFN: p_x, p_y; the pair codes expanded (two 1600 x D matrices), their product, the cube, 1 / (|p_x||p_y|)
    Mx, My = W["xy"][:F_] * W["gm"][None, :], W["xy"][F_:] * W["gm"][None, :]
    Ex = np.repeat(Mx, F_, axis=0)                       # row i F + j = p_x[i]
    Ey = np.tile(My, (F_, 1))                            # row i F + j = p_y[j]
    xm = he.ensure(xm, 2, 4.0)
    px, py = he.matvec(xm, Mx), he.matvec(xm, My)
    X, Y = he.matvec(xm, Ex), he.matvec(xm, Ey)
    tr("px", px, F_)
    X, Y = he.ensure(X, 1, 4.0), he.ensure(Y, 1, 4.0)
    xy = he.mul(X, Y)
    xy = he.ensure(xy, 1, 1.0)
    cube = he.matvec(xy, math.sqrt(D0) * W["C"])
    tr("cube (unnormalized)", cube, D)
    px, py = he.ensure(px, 3, 4.0), he.ensure(py, 3, 4.0)
    nx = he.rotsum(he.mul(px, px), [1, 2, 4, 8, 16, 32])
    ny = he.rotsum(he.mul(py, py), [1, 2, 4, 8, 16, 32])
    nn = he.mulp(he.mul(he.addp(nx, np.full(S, 1e-6)), he.addp(ny, np.full(S, 1e-6))), np.eye(1, S, 0)[0])
    nn = he.rotsum(nn, [-1, -2, -4, -8, -16, -32, -64, -128, -256, -512, -1024])
    tr("|px|^2 |py|^2", nn, 1)
    nn = he.ensure(nn, dp, 0.1)
    rn = he.cheb(nn, lambda v: 1.0 / math.sqrt(v), 0.0005, 0.06, deg)
    tr("1 / (|px| |py|)", rn, 1)
    cube, rn = he.ensure(cube, 1, 64.0), he.ensure(rn, 1, 512.0)
    y = he.mul(cube, rn)
    xm = he.ensure(xm, 1, 4.0)
    return he.add(xm, y)


def reference(cfg, W, x0, t):
    """The float intermediates of the decode step at t (fhe/ref.py's block, raw K / V), for --trace."""
    D, H, dh, F_ = cfg.D, cfg.H, cfg.DH, cfg.F
    q, k, v = F.qkv_rows(cfg, W, x0[:t + 1], range(t + 1))
    x = x0[t]
    ms = (x * x).sum() / W["D0"] + 1e-5
    ref = {"mean square": [ms], "1/rms": [1 / math.sqrt(ms)], "h": x / math.sqrt(ms),
           "q": q[t] / math.sqrt(dh), "K": k.reshape(-1)}
    s = np.zeros(((t + 1) * D))
    pz = np.zeros(((t + 1) * D))
    P = np.zeros((H, t + 1))
    for h in range(H):
        sl = slice(h * dh, (h + 1) * dh)
        sh = k[:, sl] @ q[t, sl] / math.sqrt(dh)
        P[h] = np.exp(sh - sh.max()) / np.exp(sh - sh.max()).sum()
        for j in range(t + 1):
            s[j * D + h * dh] = sh[j] / 8
            pz[j * D + h * dh] = P[h, j]
    ref["scores / 8"] = s
    ref["p (round 3)"] = pz
    o_ = np.concatenate([P[h] @ v[:, h * dh:(h + 1) * dh] for h in range(H)])
    ref["attention out"] = o_
    xm = x + W["o"] @ o_
    ref["xm"] = xm
    p = (W["gm"] * xm) @ W["xy"].T
    ref["px"] = p[:F_]
    nn = ((p[:F_] ** 2).sum() + 1e-6) * ((p[F_:] ** 2).sum() + 1e-6)
    ref["|px|^2 |py|^2"] = [nn]
    ref["1 / (|px| |py|)"] = [1 / math.sqrt(nn)]
    ref["cube (unnormalized)"] = math.sqrt(W["D0"]) * W["C"] @ np.outer(p[:F_], p[F_:]).reshape(-1)
    return ref, k, v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step_dir")
    ap.add_argument("--data", default="data/valid.bin")
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--t", type=int, default=7, help="the decoded position (the context is t + 1 tokens)")
    ap.add_argument("--trace", action="store_true", help="decrypt every stage against the float reference")
    ap.add_argument("--ring", type=int, default=1 << 16, help="ring dimension (below 2^16: insecure, for debugging)")
    a = ap.parse_args()

    cfg, par = F.load(a.step_dir)
    W = F.mats(cfg, par, 0)
    tok = np.fromfile(a.data, np.uint16)[a.offset:a.offset + a.t + 1].astype(np.int64)
    x0, x1 = F.integer_block0(cfg, par, tok)
    want = F.block(cfg, W, x0)[a.t]
    ref, k, v = reference(cfg, W, x0, a.t)
    D = cfg.D

    t0 = time.time()
    he = HE(ring=a.ring)
    he.check = a.trace
    print(f"CKKS: N = {he.N}, depth {he.depth}, slots {S}; keys {he.keygen_s:.1f} s", flush=True)

    def trace(name, c, n):
        if not a.trace:
            return
        got = he.dec(c, n)
        msg = f"  {name:22s} levels left {he.left(c):2d}  max |.| {np.abs(got).max():9.4g}"
        if name in ref:
            w = np.asarray(ref[name])
            if name in ("scores / 8", "p (round 3)", "K"):
                got = got[:len(w)]
            msg += f"  max err {np.abs(got[:len(w)] - w).max():.3g} (ref max {np.abs(w).max():.3g})"
        print(msg, flush=True)

    # client: encrypt the new token's residual and the cache of the earlier positions
    x = he.enc(x0[a.t])
    Kc = he.enc(k[:a.t].reshape(-1))
    Vc = he.enc(v[:a.t].reshape(-1))
    ts = time.time()
    out = step(he, cfg, W, x, Kc, Vc, a.t, trace)
    secs = time.time() - ts
    got = he.dec(out, D)
    upd = np.linalg.norm(want - x0[a.t])
    print(f"block 0, position {a.t} ({a.t + 1} tokens of context): {secs:.1f} s, {he.boots} bootstraps "
          f"({he.stats['boot_s']:.1f} s), {int(he.stats['rotations'])} rotations ({he.stats['rot_s']:.1f} s), "
          f"matvecs {he.stats['matvec_s']:.1f} s ({int(he.stats['diagonals'])} diagonals), "
          f"polynomials {he.stats['poly_s']:.1f} s")
    print(f"error vs float reference: max |.| {np.abs(got - want).max():.3g}, relative to the block's update "
          f"{np.linalg.norm(got - want) / upd:.3g}")
    print(f"float reference vs integer model: {np.linalg.norm(want - x1[a.t]) / upd:.3g}; "
          f"encrypted vs integer model: {np.linalg.norm(got - x1[a.t]) / upd:.3g}")
    print(f"total with key generation {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
