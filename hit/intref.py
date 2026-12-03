"""Integer-only Hierarchical Diffusion Transformer (Wu, Wang, Guo et al. 2026, "Hierarchical Diffusion Transformer for
End-to-End Image Generation", arXiv:2611.22962): the numpy spec of examples/hit_int.tern, bit for bit (docs/hit.md,
tests/test_hit.py).

A pixel-space diffusion transformer whose middle blocks run on *groups* of image tokens instead of the tokens:

    image -> patches -> NE encoder blocks -> group -> NM middle blocks -> ungroup (+ skip) -> ND decoder blocks -> head

Grouping (the paper's section 3.2): two ternary projections of the token features, each row normalized to unit
length (integer: q * 2^7 / isqrt(q.q)), give the symmetric affinity S = qn kn^T + kn qn^T (Q15 cosines).
Average-linkage agglomerative clustering builds the full merge tree (N - 1 merges, every merge the pair of clusters
with the highest mean affinity, exact integer sums of S); the hard partition keeps the merges with mean affinity
>= tau, a threshold calibrated once before training to the target ratio r. Soft weights A (N, K): each token's mean
affinity to each hard group through the integer softmax with temperature 2^-TR. Pooling Z = P^T H (P: A with
columns normalized), the middle blocks on [conditioning tokens, Z], ungrouping R = A M(Z), plus a skip H Wskip^T
(a ternary matrix that starts as the identity). The compression loss (the H-Net ratio loss of eq. 4) reaches the
affinity projections through sigmoids of every merge of the tree (eq. 11).

Diffusion (JiT): x_t = t x + (1 - t) eps with t = j / NT, j in 0..NT-1; the model predicts the clean image x; the
loss is MSE(x_hat, x) / (1 - t)^2 (the velocity loss), sampling is NT Euler steps of the velocity
(x_hat - x_t) / (1 - t). Conditioning by tokens only (a class token and a time token, no adaLN), as the paper's A.4.

loop: the NM middle blocks run `loop` times with the same weights (on the groups in modes 1, 2), carrying the residual
stream from one pass to the next; the backward goes through every pass and sums the shared weights' gradients.

pred: 0 the network predicts x (JiT, HiT), 1 it predicts the velocity, x_hat = x_t + (1 - t) F, 2 EDM's
preconditioning, x_hat = c_skip(t) x_t + c_out(t) F (the same loss in every case).

mode: 0 no grouping (every block at full resolution, the JiT-like baseline), 1 HiT's learned grouping, 2 a fixed
grid grouping (r consecutive tokens in raster order per group: the same compression without learning), 3 prototype
grouping after e-means (Bessa et al. 2026, arXiv:2611.09501; faiss.contrib.e_means): KP prototypes shared by all
examples, each token in the group of its nearest prototype (unit-normalized projections, spherical), the prototypes
trained by e-means' moving average of their batch means (step 2^-pa) and dead ones revived by splitting busy ones.

Integers only, with lol/intref.py's machinery: trit matrices trained by the trit update, q8r activations, gradients
as (int64, exponent) pairs (value g 2^-e). The data: 16x16 RGB images of one shape class (square, disc, triangle,
cross: two objects of the class, palette colours on a palette background) with their segmentation, so grouping
purity can be measured.
"""

import numpy as np

from tern.intref_trainstep import sched as lr_sched
from lol.intref import MASKED, bl, fit, gadd, isoftmax, mabs, mm, q8r, q8r_bwd, rand32, ternary
from tern.intref import iexp, isqrt, rshr
from tern import intref_params as PR
from tern.intref_update import TrainState, apply_update

I64 = np.int64
NCLS = 4
CLASSES = ("square", "disc", "triangle", "cross")
PAL = np.array([[64, -64, -64], [-64, 64, -64], [-64, -64, 64], [64, 64, -64], [-64, 64, 64], [64, -64, 64]], I64)
NPAL = 6
MATS = ("q", "k", "v", "o", "1", "2")


def rdiv(a, b):
    """round(a / b) for b > 0, ties up: floor((2a + b) / 2b)."""
    return (2 * a + b) // (2 * b)


def sfit(x, e, bits):
    """a scalar (int) rescaled to `bits` bits: (x', e')."""
    m = abs(x)
    if m == 0:
        return x, e
    s = bl(m) - bits
    if s > 0:
        return int(rshr(I64(x), s)), e - s
    return x << (-s), e - s


def isig(x):
    """sigmoid of Q16 x -> Q15 (floor)."""
    e = iexp(-np.abs(x))
    return np.where(x <= 0, (e << 15) // ((1 << 30) + e), (1 << 45) // ((1 << 30) + e))


# ------------------------------------------------------------------ the data


def shape_mask(cls, dy, dx, r):
    ay, ax = np.abs(dy), np.abs(dx)
    sq = np.maximum(ax, ay) <= r
    disc = dx * dx + dy * dy <= r * r + r
    tri = (dy >= -r) & (dy <= r) & (2 * ax <= dy + r)
    cross = ((3 * ax <= r) & (ay <= r)) | ((3 * ay <= r) & (ax <= r))
    return np.where(cls == 0, sq, np.where(cls == 1, disc, np.where(cls == 2, tri, cross)))


def images(B, IMG, seed, ctr):
    """B images (B, IMG, IMG, 3) in [-64, 64], their classes (B), pixel labels (B, IMG, IMG): 0 background, 1, 2."""
    u = rand32((B, 10), seed, ctr)
    cls = u[:, 0] % NCLS
    bg = u[:, 1] % 6
    yy = np.arange(IMG)[None, :, None]
    xx = np.arange(IMG)[None, None, :]
    img = np.broadcast_to(PAL[bg][:, None, None, :], (B, IMG, IMG, 3)).copy()
    lab = np.zeros((B, IMG, IMG), I64)
    c3 = cls[:, None, None]
    for o in range(2):
        col = (bg + 1 + u[:, 2 + o] % 5) % 6
        cy = 2 + u[:, 4 + 3 * o] % (IMG - 4)
        cx = 2 + u[:, 5 + 3 * o] % (IMG - 4)
        r = 2 + u[:, 6 + 3 * o] % 4
        m = shape_mask(c3, yy - cy[:, None, None], xx - cx[:, None, None], r[:, None, None])
        img = np.where(m[..., None], PAL[col][:, None, None, :], img)
        lab = np.where(m, o + 1, lab)
    return img, cls, lab


def patchify(img, PS):
    B, IMG = img.shape[0], img.shape[1]
    G = IMG // PS
    rest = img.shape[3:]
    t = img.reshape((B, G, PS, G, PS) + rest)
    t = t.transpose((0, 1, 3, 2, 4) + tuple(range(5, 5 + len(rest))))
    return t.reshape(B, G * G, -1)


def unpatchify(p, PS, C):
    B, N = p.shape[0], p.shape[1]
    G = int(round(N ** 0.5))
    t = p.reshape(B, G, G, PS, PS, C).transpose(0, 1, 3, 2, 4, 5)
    return t.reshape(B, G * PS, G * PS, C)


def patch_labels(lab, PS):
    """each patch's label: the most frequent pixel label (the smallest on ties)."""
    pl = patchify(lab, PS)                                                  # (B, N, PS PS)
    cnt = np.stack([(pl == v).sum(-1) for v in range(3)], -1)
    return cnt.argmax(-1)


def noise(shape, seed, ctr):
    """approximately Gaussian, std 64: the Irwin-Hall sum of 4 uniforms."""
    n = int(np.prod(shape))
    u = rand32((4, n), seed, ctr)
    s = u.sum(0) - (1 << 33)
    return rshr(s * 111, 32).reshape(shape)


def text_lines(path, W):
    """a text file's lines as bytes (lines, W): each line cut to W bytes and padded with newlines (10)."""
    data = open(path, "rb").read()
    lines = data.split(b"\n")
    if lines[-1] == b"":
        lines = lines[:-1]
    out = np.full((len(lines), W), 10, I64)
    for i, ln in enumerate(lines):
        ln = ln[:W]
        out[i, :len(ln)] = list(ln)
    return out


def byte_class(b):
    """0 whitespace and control (<= 32), 1 word bytes (letters, digits, _, and >= 128: UTF-8), 2 symbols."""
    word = ((b >= 48) & (b <= 57)) | ((b >= 65) & (b <= 90)) | ((b >= 97) & (b <= 122)) | (b == 95) | (b >= 128)
    return np.where(b <= 32, 0, np.where(word, 1, 2))


def text_labels(idx):
    """each token's label: the most frequent class of its bytes (the smallest on ties)."""
    cl = byte_class(idx)
    return np.stack([(cl == v).sum(-1) for v in range(3)], -1).argmax(-1)


def trit_code(v, n):
    """balanced-ternary digits of v (least significant first): (..., n) in {-1, 0, 1}."""
    out = []
    for _ in range(n):
        r = (v + 1) % 3 - 1
        out.append(r)
        v = (v - r) // 3
    return np.stack(out, -1)


def log2q10(p):
    """log2 of p >= 1 in Q10 (floor of the bits of a 10-step repeated squaring)."""
    m = p.astype(I64)
    n = np.full(m.shape, 30, I64)
    for _ in range(31):                                 # normalize to [2^30, 2^31): p = m 2^(n - 30)
        d = (m < (1 << 30)).astype(I64)
        m = m << d
        n = n - d
    f = np.zeros_like(m)
    for _ in range(10):
        m = (m * m) >> 30
        b = (m >= (1 << 31)).astype(I64)
        f = f * 2 + b
        m = np.where(b > 0, m >> 1, m)
    return (n << 10) + f


def render(row):
    """a line of bytes as text: printable ASCII as itself, newline (the padding) as a space, the rest as ?."""
    return "".join(chr(b) if 32 <= b < 127 else (" " if b == 10 else "?") for b in row.tolist())


def colour_index(img):
    """palette images (..., 3) -> colour indices (...)."""
    return ((img[..., None, :] == PAL).all(-1) * np.arange(6)).sum(-1)


def image_stats(cidx):
    """(agreement: the share of horizontally and vertically adjacent pixel pairs of one colour, x1000; colours per
    image, x1000) of colour-index images (B, IMG, IMG)."""
    B, n = cidx.shape[0], cidx.shape[1]
    agree = int((cidx[:, :, 1:] == cidx[:, :, :-1]).sum() + (cidx[:, 1:, :] == cidx[:, :-1, :]).sum())
    cols = int(sum((cidx == k).any((1, 2)).sum() for k in range(6)))
    return agree * 1000 // (B * 2 * n * (n - 1)), cols * 1000 // B


# ------------------------------------------------------------------ the model


class Config:
    def __init__(self, mode=1, IMG=16, PS=2, D=32, H=4, F=64, DG=16, NE=1, NM=2, ND=1, r=2, B=16, NT=16, emb=256,
                 pins=2, AS=4, TR=2, TB=4, lam=4, ncal=2, eta=20000, gamma=100, gstep=1, pred=0, overfit=0, levels=0, tadd=0, disc=0, ZS=9, wcap=8, posfix=0, alibi=0, alpha=32768, nsteps=0, wq=0, lr=33554432, sched=0, total=0, warmup=-1, start=0, ckpt=0, text=0, corpus="docs/LANGUAGE.md", loop=1, KP=64, pa=4, seed=1):
        self.mode, self.IMG, self.PS, self.D, self.H, self.F, self.DG = mode, IMG, PS, D, H, F, DG
        self.NE, self.NM, self.ND, self.r, self.B, self.NT, self.emb, self.pins = NE, NM, ND, r, B, NT, emb, pins
        self.AS, self.TR, self.TB, self.lam, self.ncal = AS, TR, TB, lam, ncal
        self.eta, self.gamma, self.gstep, self.pred, self.overfit, self.seed = eta, gamma, gstep, pred, overfit, seed
        self.levels, self.tadd = levels, tadd
        self.disc, self.ZS, self.wcap, self.posfix, self.alibi = disc, ZS, wcap, posfix, alibi
        self.alpha, self.wq, self.lr = alpha, wq, lr
        self.sched, self.total, self.warmup, self.start = sched, total, warmup, start   # (ckpt: the program's)
        self.nsteps = nsteps or NT              # sampling steps of the discrete sampler
        self.text, self.corpus = text, corpus
        self.loop = loop                        # the middle blocks run `loop` times (shared weights)
        self.KP, self.pa = KP, pa               # mode 3: prototypes, their moving-average step 2^-pa
        if text:                                # text: a grid of GS lines x GS PP bytes, a token = PP bytes of a line
            disc = self.disc = 1
        self.V = 256 if text else NPAL          # the discrete alphabet: bytes, or the palette colours
        self.C = 3
        self.N = (IMG // PS) ** 2
        self.PD = self.C * PS * PS
        self.PP = PS * PS                                   # pixels per patch
        self.PDin = self.PP * (NPAL + 1) if disc else self.PD     # discrete: one-hot colour or mask per pixel
        if text:
            self.PDin = self.PP * 7                                 # text: a byte's 6 trits and the mask trit
        self.PDout = self.PP * self.V if disc else self.PD        # discrete: a logit per colour (byte) per pixel
        self.L = self.N + 2
        self.NB = NE + NM + ND


class IntHiT:
    def __init__(self, c):
        self.c = c
        s, D, F = c.seed, c.D, c.F
        self.W, self.names = [], []

        def mat(name, r, cols):
            i = len(self.W)
            self.W.append(ternary((r, cols), s, 10 + i))
            self.names.append(name)
            return i

        self.iIN = mat("in", D, c.PDin)
        self.iPOS = mat("pos", c.N, D)
        if c.posfix:                        # 2-D thermometer codes: +1 where row (column) >= k, k = 1 .. GS - 1
            GS = c.IMG // c.PS
            n = np.arange(c.N)
            k = np.arange(1, GS)
            code = np.concatenate([(n[:, None] // GS >= k) * 2 - 1, (n[:, None] % GS >= k) * 2 - 1], 1)
            self.W[self.iPOS][:, :2 * (GS - 1)] = code
        self.iCLS = mat("cls", NCLS, D)
        self.iTIME = mat("time", c.NT, D)
        self.iOUT = mat("out", c.PDout, D)
        self.blk = []
        for b in range(c.NB):
            shapes = ((D, D), (D, D), (D, D), (D, D), (F, D), (D, F))
            self.blk.append([mat(f"b{b}.{m}", *sh) for m, sh in zip(MATS, shapes)])
        if c.mode in (1, 3):
            self.iGQ = mat("gq", c.DG, D)
        if c.mode == 1:
            self.iGK = mat("gk", c.DG, D)
        if c.mode != 0:
            self.iSK = mat("skip", D, D)
            self.W[self.iSK] = np.eye(D, dtype=np.int8)
        self.st = [TrainState(w.shape[0], w.shape[1], s * 1000 + i) for i, w in enumerate(self.W)]
        if c.wq:
            # the integer hybrid's weights (docs/integer_hybrid.md "Formats"): an int16 master P (|P| <= 32512) and a
            # per-row scale e (Q32 of the int8 copy rshr(P, 8): real = P e / 2^40), trained by its "srm" rule.
            # Initialized to the ternary model's trits exactly: P = t 2^14, e = 2^26.
            self.pst = [PR.ParamState(w.astype(I64) << 14, s * 1000 + i, "srm", e=np.full(w.shape[0], 1 << 26, I64),
                                      qmax=32512, ebits=40) for i, w in enumerate(self.W)]
            self.RW = [self.real(i) for i in range(len(self.W))]
        self.G = np.full((c.NB + 1, 2, D), 64, I64)
        self.Bf = np.zeros((c.NB + 1, 2, D), I64)
        self.OG = np.full(c.PD, 64, I64)
        self.tau = 0
        self.t = 0
        self.PQ = np.zeros((c.KP, c.DG), I64)             # mode 3: prototypes, unit length 2^23
        self.PN = np.zeros(c.KP, I64)                     # their moving-average masses (Q16)
        if c.text:
            GS = c.IMG // c.PS
            self.lines = text_lines(c.corpus, GS * c.PP)
            self.ntr = len(self.lines) * 9 // 10                # training windows start in the first 90 % of lines
            assert len(self.lines) - self.ntr >= GS, "the corpus is too short"
        self.lrnow = c.lr

    def w(self, i):
        return self.W[i].astype(I64)

    def real(self, i):
        """wq: matrix i's real weights in Q16 from its int8 copy: rshr(rshr(P, 8) e, 16)."""
        st = self.pst[i]
        return rshr(rshr(st.P, 8) * st.e[:, None], 16)

    def lin(self, x, i):
        """x W_i^T: trits, or (wq) the real weights (Q16)."""
        if self.c.wq:
            return rshr(mm(x, self.RW[i].T), 16)
        return mm(x, self.w(i).T)

    def back(self, g, i):
        """g W_i and the exponent it adds."""
        if self.c.wq:
            return mm(g, self.RW[i]), 16
        return mm(g, self.w(i)), 0

    def tab(self, i, idx, scale):
        """rows idx of table i, times scale."""
        if self.c.wq:
            return rshr(self.RW[i][idx] * scale, 16)
        return self.w(i)[idx] * scale

    # -------------------------------------------------------------- blocks (lol/intref.py's, bidirectional)

    def film_fwd(self, x, slot, which):
        a, k = q8r(x)
        v = rshr(a * self.G[slot, which] + (self.Bf[slot, which] << 6), 6)
        return np.clip(v, -127, 127), (a, k, v, slot, which)

    def alibi_bias(self):
        """2-D ALiBi (alibi=S): head h's scores get -(S >> h) per unit of Manhattan distance between patches (Q16);
        the conditioning tokens are at distance 0 from everything. (H, L, L)."""
        c = self.c
        GS = c.IMG // c.PS
        n = np.arange(c.L) - 2
        r, q = np.where(n >= 0, n // GS, 0), np.where(n >= 0, n % GS, 0)
        d = np.abs(r[:, None] - r[None]) + np.abs(q[:, None] - q[None])
        d = np.where((n[:, None] >= 0) & (n[None] >= 0), d, 0)
        return -d[None] * (c.alibi >> np.arange(c.H))[:, None, None]

    def full_res(self, b):
        """block b runs on the image tokens (not the groups): the ALiBi bias applies."""
        c = self.c
        return c.mode == 0 or b < c.NE or b >= c.NE + c.NM

    def attn_fwd(self, blk, slot, x, valid):
        c = self.c
        B, L, D = x.shape
        H, hd = c.H, D // c.H
        a, ca = self.film_fwd(x, slot, 0)
        q, kq = q8r(self.lin(a, blk[0]))
        k, kk = q8r(self.lin(a, blk[1]))
        v, kv = q8r(self.lin(a, blk[2]))
        hs = lambda t: t.reshape(B, L, H, hd).transpose(0, 2, 1, 3)
        qh, kh, vh = hs(q), hs(k), hs(v)
        sc = mm(qh, kh.transpose(0, 1, 3, 2)) << c.AS
        if c.alibi and self.full_res(slot):
            sc = sc + self.alibi_bias()[None]
        i = np.arange(L)
        mask = valid[:, None, None, :] | (i[None, :] == i[:, None])[None, None]
        P = isoftmax(sc, mask)
        o = rshr(mm(P, vh), 15).transpose(0, 2, 1, 3).reshape(B, L, D)
        out = self.lin(o, blk[3])
        return out, (ca, a, q, kq, k, kk, v, kv, qh, kh, vh, P, o)

    def mlp_fwd(self, blk, slot, h1):
        bb, cb = self.film_fwd(h1, slot, 1)
        z = self.lin(bb, blk[4])
        u, ku = q8r(np.maximum(z, 0))
        return self.lin(u, blk[5]), (cb, bb, z, u, ku)

    def block_fwd(self, b, x, valid):
        blk = self.blk[b]
        att, ca = self.attn_fwd(blk, b, x, valid)
        m, cm = self.mlp_fwd(blk, b, x + att)
        return att + m, (b, ca, cm)

    def gw(self, i, G, x):
        g, e = G
        n = g.shape[-1]
        self.grads[i] = gadd(self.grads.get(i), (mm(g.reshape(-1, n).T, x.reshape(-1, x.shape[-1])), e))

    def film_bwd(self, G, cache):
        a, k, v, slot, which = cache
        g, e = fit(*G, 40)
        gu = np.where(np.abs(v) <= 127, g, 0)
        D = g.shape[-1]
        key = (slot, which)
        self.ggain[key] = gadd(self.ggain.get(key), ((gu * a).reshape(-1, D).sum(0), e + 6))
        self.gbias[key] = gadd(self.gbias.get(key), (gu.reshape(-1, D).sum(0), e))
        return q8r_bwd(gu * self.G[slot, which], e + 6, k)

    def lin_bwd(self, i, G, x, k):
        if k is not None:
            G = q8r_bwd(*G, k)
        g, e = fit(*G, 30)
        self.gw(i, (g, e), x)
        v, x = self.back(g, i)
        return v, e + x

    def attn_bwd(self, blk, G, cache):
        c = self.c
        ca, a, q, kq, k, kk, v, kv, qh, kh, vh, P, o = cache
        B, L, D = a.shape
        H, hd = c.H, D // c.H
        hs = lambda t: t.reshape(B, L, H, hd).transpose(0, 2, 1, 3)
        un = lambda t: t.transpose(0, 2, 1, 3).reshape(B, L, D)
        g, e = fit(*G, 30)
        self.gw(blk[3], (g, e), o)
        v, x = self.back(g, blk[3])
        go, eo = fit(v, e + x, 28)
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
        b, ca, cm = cache
        blk = self.blk[b]
        gm = self.mlp_bwd(blk, G, cm)
        gh1 = gadd(G, gm)
        return gadd(gm, self.attn_bwd(blk, gh1, ca))

    def blocks_fwd(self, bs, s, valid, tape):
        for b in bs:
            dl, cache = self.block_fwd(b, s, valid)
            s = s + (dl if self.c.alpha == 32768 else rshr(dl * self.c.alpha, 15))    # damped residual update
            tape.append(cache)
        return s

    def blocks_bwd(self, G, tape):
        a = self.c.alpha
        for cache in reversed(tape):
            G = gadd(G, self.block_bwd(G if a == 32768 else (G[0] * a, G[1] + 15), cache))
        return G

    # -------------------------------------------------------------- grouping

    def affinity(self, H):
        """H (B, N, D) -> (S (B, N, N) Q15 cosines, cache)."""
        a, ka = q8r(H)
        q = self.lin(a, self.iGQ)
        k = self.lin(a, self.iGK)
        nq = np.maximum(isqrt((q * q).sum(-1, keepdims=True)), 1)
        nk = np.maximum(isqrt((k * k).sum(-1, keepdims=True)), 1)
        qn = rdiv(q << 7, nq)
        kn = rdiv(k << 7, nk)
        S = mm(qn, kn.transpose(0, 2, 1)) + mm(kn, qn.transpose(0, 2, 1))
        return S, (a, ka, nq, nk, qn, kn)

    def proj(self, H):
        """mode 3: H (B, N, D) -> the unit-normalized projection qn (B, N, DG) (length 2^7), cache."""
        a, ka = q8r(H)
        q = self.lin(a, self.iGQ)
        nq = np.maximum(isqrt((q * q).sum(-1, keepdims=True)), 1)
        qn = rdiv(q << 7, nq)
        return qn, (a, ka, nq, qn)

    def init_protos(self):
        """mode 3: the prototypes start as the projections of KP tokens of a training batch (e-means starts from
        data points), with mass 2^-16."""
        c = self.c
        xt, cls, j = self.train_batch(8000000)[:3]
        s, valid = self.embed(xt, j, cls)
        qn, _ = self.proj(self.blocks_fwd(range(c.NE), s, valid, [])[:, 2:])
        pick = rand32((c.KP,), c.seed, 8100000) % (c.B * c.N)
        self.PQ = qn.reshape(-1, c.DG)[pick] << 16
        self.PN = np.ones(c.KP, I64)

    def proto_update(self, qn, lab):
        """mode 3, after a training step: e-means' update (faiss e_means.py _apply_statistics) in integers. Every
        mass decays, N <- (1 - 2^-pa) N; a prototype with n tokens in the batch: N <- N + 2^-pa n,
        c <- c + (2^-pa n / N) (batch mean - c), then back to unit length (spherical e-means)."""
        c = self.c
        q = qn.reshape(-1, c.DG)
        oh = (lab.reshape(-1)[:, None] == np.arange(c.KP)[None, :]).astype(I64)
        n = oh.sum(0)
        sm = mm(oh.T, q)
        self.PN = rshr(self.PN * ((1 << c.pa) - 1), c.pa)
        add = rshr(n << 16, c.pa)
        mass = self.PN + add
        mean = rdiv(sm << 16, np.maximum(n, 1)[:, None])
        w = rdiv(add << 16, np.maximum(mass, 1))
        P = self.PQ + rshr(w[:, None] * (mean - self.PQ), 16)
        P = rdiv(P << 23, np.maximum(isqrt((P * P).sum(-1)), 1)[:, None])
        hit = n > 0
        self.PQ = np.where(hit[:, None], P, self.PQ)
        self.PN = np.where(hit, mass, self.PN)

    def proto_revive(self):
        """mode 3, every 5 steps: prototypes with mass below a tenth of the mean are replaced by splitting the
        heaviest others (e-means picks donors at random by mass; here the heaviest, ties to the lower index): the
        donor and the copy move apart by 2^-10 of each coordinate, alternating signs, and share the donor's mass."""
        c = self.c
        unused = self.PN * 10 * c.KP < self.PN.sum()
        donors = ~unused & (self.PN > 0)
        k = min(int(unused.sum()), int(donors.sum()))
        if k == 0:
            return
        src = np.argsort(-np.where(donors, self.PN, -1), kind="stable")[:k]
        dst = np.flatnonzero(unused)[:k]
        sign = np.where(np.arange(c.DG) % 2 == 0, 1, -1)
        off = rshr(self.PQ[src] * sign, 10)
        half = self.PN[src] // 2
        self.PQ[dst] = self.PQ[src] + off
        self.PQ[src] = self.PQ[src] - off
        self.PN[dst] = half
        self.PN[src] = half

    def cluster(self, S, tau):
        """the full average-linkage merge tree of every example: heights (B, N-1) (mean affinity Q23), the merged
        clusters' memberships U, V (B, N-1, N), and the hard labels (each token's cluster representative, the
        cluster's smallest index) after the merges of height >= tau (tau None: all)."""
        B, N = S.shape[0], S.shape[1]
        Ss = S.copy()
        sz = np.ones((B, N), I64)
        alive = np.ones((B, N), bool)
        lab = np.broadcast_to(np.arange(N), (B, N)).copy()
        labh = lab.copy()
        act = np.ones(B, bool)
        iu = np.arange(N)[:, None] < np.arange(N)[None, :]
        hts = np.zeros((B, N - 1), I64)
        U = np.zeros((B, N - 1, N), I64)
        V = np.zeros((B, N - 1, N), I64)
        ar = np.arange(B)
        for m in range(N - 1):
            mean = (Ss << 8) // (sz[:, :, None] * sz[:, None, :])
            ok = alive[:, :, None] & alive[:, None, :] & iu[None]
            mean = np.where(ok, mean, MASKED).reshape(B, N * N)
            f = mean.argmax(1)
            a, b = f // N, f % N
            h = mean[ar, f]
            hts[:, m] = h
            U[:, m] = lab == a[:, None]
            V[:, m] = lab == b[:, None]
            oa = (np.arange(N)[None, :] == a[:, None]).astype(I64)
            ob = (np.arange(N)[None, :] == b[:, None]).astype(I64)
            # row and column a += row and column b (Ss stays symmetric): outer products of b's row
            rb = Ss[ar, b]                                                  # (B, N)
            cb = rb + oa * Ss[ar, b, b][:, None]
            Ss = Ss + oa[:, :, None] * rb[:, None, :] + cb[:, :, None] * oa[:, None, :]
            sz = sz + oa * (sz * ob).sum(1, keepdims=True)
            alive = alive & (ob == 0)
            lab = np.where(lab == b[:, None], a[:, None], lab)
            if tau is not None:
                act = act & (h >= tau)
                labh = np.where(act[:, None], lab, labh)
        return hts, U, V, labh

    def members(self, labh):
        """hard labels -> (Mem (B, N, K) 0/1, valid groups (B, K), K per example)."""
        B, N = labh.shape
        rep = (labh == np.arange(N)[None, :]).astype(I64)
        Kb = rep.sum(1)
        K = int(Kb.max())
        rank = mm(rep, np.triu(np.ones((N, N), I64))) - 1                    # rank of every representative
        slot = np.take_along_axis(rank, labh, 1)
        Mem = (slot[:, :, None] == np.arange(K)[None, None, :]).astype(I64)
        gv = np.arange(K)[None, :] < Kb[:, None]
        return Mem, gv, Kb

    def group_fwd(self, H):
        c = self.c
        B, N, D = H.shape
        gt = {}
        if c.mode == 1:
            S, ac = self.affinity(H)
            hts, U, V, labh = self.cluster(S, self.tau)
            Mem, gv, Kb = self.members(labh)
            cnt = np.maximum(Mem.sum(1), 1)                                     # (B, K)
            e = mm(S, Mem) // cnt[:, None, :]
            A = isoftmax(e << (c.TR + 1), np.broadcast_to(gv[:, None, :], e.shape))
            gt.update(S=S, ac=ac, hts=hts, U=U, V=V, cnt=cnt)
        elif c.mode == 3:
            qn, ac = self.proj(H)
            Pq = rshr(self.PQ, 16)                                              # length 2^7
            sc = mm(qn, Pq.T)                                                   # (B, N, KP)
            lab = sc.argmax(-1)                                                 # the nearest prototype
            labh = (lab[:, :, None] == lab[:, None, :]).argmax(-1)              # the group's first token
            Mem, gv, Kb = self.members(labh)
            cnt = np.maximum(Mem.sum(1), 1)
            gp = (Mem * lab[:, :, None]).sum(1) // cnt                         # each group's prototype (B, K)
            Pg = Pq[gp]                                                         # (B, K, DG)
            e = 2 * mm(qn, Pg.transpose(0, 2, 1))                               # Q15 cosines to the groups
            A = isoftmax(e << (c.TR + 1), np.broadcast_to(gv[:, None, :], e.shape))
            gt.update(ac=ac, lab=lab, Pg=Pg)
        else:
            slot = np.arange(N) // c.r
            Mem = np.broadcast_to((slot[:, None] == np.arange(N // c.r)[None, :]).astype(I64), (B, N, N // c.r))
            gv = np.ones((B, N // c.r), bool)
            Kb = np.full(B, N // c.r, I64)
            A = Mem << 15
        cA = np.maximum(A.sum(1), 1)                                            # (B, K)
        Z = (mm(A.transpose(0, 2, 1), H) + cA[:, :, None] // 2) // cA[:, :, None]
        gt.update(Mem=Mem, gv=gv, Kb=Kb, A=A, cA=cA, Z=Z)
        return gt

    def calibrate(self, ncal):
        """tau: the merge height that keeps N / r groups per example on average, over ncal noised batches."""
        c = self.c
        hs = []
        for i in range(ncal):
            xt, cls, j = self.train_batch(8000000 + 4 * i)[:3]
            s, valid = self.embed(xt, j, cls)
            s = self.blocks_fwd(range(c.NE), s, valid, [])
            S, _ = self.affinity(s[:, 2:])
            hts, _, _, _ = self.cluster(S, None)
            hs.append(hts.reshape(-1))
        h = np.sort(np.concatenate(hs))[::-1]
        m = ncal * c.B * c.N * (c.r - 1) // c.r
        self.tau = int(h[m - 1])

    # -------------------------------------------------------------- the model

    def embed(self, xt, j, cls):
        c = self.c
        B = len(j)
        xin = np.clip(xt, -127, 127)
        sp = (self.lin(xin, self.iIN) << c.pins) + self.tab(self.iPOS, np.arange(c.N), c.emb)[None]
        if c.tadd:
            sp = sp + self.tab(self.iTIME, j, c.emb)[:, None, :]
        sc = np.stack([self.tab(self.iCLS, cls, c.emb), self.tab(self.iTIME, j, c.emb)], 1)
        return np.concatenate([sc, sp], 1), np.ones((B, c.L), bool)

    def forward(self, xt, j, cls):
        c = self.c
        B = len(j)
        tape = {"xin": np.clip(xt, -127, 127), "j": j, "cls": cls, "enc": [], "mid": [], "dec": []}
        s, valid = self.embed(xt, j, cls)
        s = self.blocks_fwd(range(c.NE), s, valid, tape["enc"])
        if c.mode == 0:
            for _ in range(c.loop):
                s = self.blocks_fwd(range(c.NE, c.NE + c.NM), s, valid, tape["mid"])
            s = self.blocks_fwd(range(c.NE + c.NM, c.NB), s, valid, tape["mid"])
        else:
            H = s[:, 2:]
            gt = self.group_fwd(H)
            m = np.concatenate([s[:, :2], gt["Z"]], 1)
            mv = np.concatenate([np.ones((B, 2), bool), gt["gv"]], 1)
            for _ in range(c.loop):                      # looping: the middle blocks again, on the groups
                m = self.blocks_fwd(range(c.NE, c.NE + c.NM), m, mv, tape["mid"])
            Mz = m[:, 2:]
            R = rshr(mm(gt["A"], Mz), 15)
            a, ka = q8r(H)
            skip = self.lin(a, self.iSK) << ka
            s = np.concatenate([m[:, :2], R + skip], 1)
            s = self.blocks_fwd(range(c.NE + c.NM, c.NB), s, valid, tape["dec"])
            gt.update(H=H, Mz=Mz, a=a, ka=ka)
            tape["g"] = gt
        h, ch = self.film_fwd(s[:, 2:], c.NB, 0)
        z = self.lin(h, self.iOUT)
        if c.disc:
            tape["head"] = (h, ch, z)
            return z, tape
        xhat = rshr(z * self.OG, 8)
        if c.pred == 1:                     # velocity: x_hat = x_t + (1 - t) F
            xhat = xt + ((c.NT - j)[:, None, None] * xhat + c.NT // 2) // c.NT
        elif c.pred == 2:                   # EDM preconditioning: x_hat = c_skip x_t + c_out F
            cs, co = self.precond()
            xhat = rshr(cs[j][:, None, None] * xt + co[j][:, None, None] * xhat, 15)
        tape["head"] = (h, ch, z)
        return xhat, tape

    # -------------------------------------------------------------- backward

    def comp_grad(self, gt):
        """the compression loss's gradient for S (B, N, N) (a pair), from the sigmoids of every merge height."""
        c = self.c
        B, N = gt["S"].shape[0], gt["S"].shape[1]
        SK, SN = int(gt["Kb"].sum()), B * N
        x16 = rshr(gt["hts"] - self.tau, 7 - c.TB)
        sg = isig(x16)
        sp = sg * (32768 - sg)                                                  # sigma' Q30
        lsc = c.PP * N if c.disc else 2048 * N * c.PD      # the loss units of the gradients (docs/hit.md)
        coef = ((lsc * (c.r * SK - SN) * c.r) << 20) // ((c.r - 1) * B * N * N)
        cq, ecq = sfit(coef, 20, 24)
        gx = -(sp * cq)
        gx, ex = fit(gx, 46 + ecq + c.lam + 7 - c.TB, 30)
        uv = gt["U"].sum(-1) * gt["V"].sum(-1)
        w = rdiv(gx << 12, uv)
        dS = mm(gt["U"].transpose(0, 2, 1), w[:, :, None] * gt["V"])
        return dS, ex + 4

    def group_bwd(self, gH, gR, gMz0, gt):
        """gR: G for R (= G for the decoder's patch input), gMz0: G for Z from the middle blocks; -> G for H."""
        c = self.c
        A, cA, Z, H = gt["A"], gt["cA"], gt["Z"], gt["H"]
        # skip: H Wskip^T per row 2^ka (straight through the clamp)
        g, e = fit(*gR, 30)
        kmin = int(gt["ka"].min())
        self.gw(self.iSK, fit(g << (gt["ka"] - kmin), e - kmin, 30), gt["a"])
        v, x = self.back(g, self.iSK)
        gH = gadd(gH, (v, e + x))
        # ungroup R = rshr(A Mz, 15): G for Mz is gMz0 (computed by the caller), G for A
        g24, e24 = fit(*gR, 24)
        dA = (mm(g24, gt["Mz"].transpose(0, 2, 1)), e24 + 15)
        # pool Z = A^T H / cA
        gz, ez = fit(*gMz0, 24)
        gH = gadd(gH, (mm(A, rdiv(gz << 15, cA[:, :, None])), ez + 15))
        if c.mode == 2:
            return gH
        gz, ez = fit(*gMz0, 20)
        num = mm(H, gz.transpose(0, 2, 1)) - (Z * gz).sum(-1)[:, None, :]
        dA = gadd(dA, (rdiv(num, cA[:, None, :]), ez))
        # soft weights A = softmax(e << (TR + 1))
        ga, ea = fit(*dA, 28)
        X = A * ((ga << 15) - (A * ga).sum(-1, keepdims=True))
        de, ee = fit(X, ea + 31 - (c.TR + 1), 30)
        if c.mode == 3:                     # e = 2 qn Pg^T: G for qn, then through the normalization to gq
            a, ka, nq, qn = gt["ac"]
            d24, e2 = fit(2 * mm(de, gt["Pg"]), ee, 24)
            num = (d24 << 14) - qn * (qn * d24).sum(-1, keepdims=True)
            return gadd(gH, q8r_bwd(*self.lin_bwd(self.iGQ, (rdiv(num, nq), e2 + 7), a, None), ka))
        dd = rdiv(de << 12, gt["cnt"][:, None, :])
        dS = (mm(dd, gt["Mem"].transpose(0, 2, 1)), ee + 12)
        if c.lam < 40:
            dS = gadd(dS, self.comp_grad(gt))
        ds, es = fit(*dS, 24)
        Ds = ds + ds.transpose(0, 2, 1)
        a, ka, nq, nk, qn, kn = gt["ac"]
        Ga = None
        for i, dn, xn, nx in ((self.iGQ, mm(Ds, kn), qn, nq), (self.iGK, mm(Ds, qn), kn, nk)):
            d24, e2 = fit(dn, es, 24)
            num = (d24 << 14) - xn * (xn * d24).sum(-1, keepdims=True)
            Ga = gadd(Ga, self.lin_bwd(i, (rdiv(num, nx), e2 + 7), a, None))
        return gadd(gH, q8r_bwd(*Ga, ka))

    def backward(self, tape, G):
        c = self.c
        B, N, D = len(tape["j"]), c.N, c.D
        self.grads, self.ggain, self.gbias = {}, {}, {}
        h, ch, z = tape["head"]
        if c.disc:
            gp = self.film_bwd(self.lin_bwd(self.iOUT, G, h, None), ch)
        elif c.pred == 1:
            G = (G[0] * (c.NT - tape["j"])[:, None, None], G[1] + bl(c.NT) - 1)
        elif c.pred == 2:
            G = (G[0] * self.precond()[1][tape["j"]][:, None, None], G[1] + 15)
        if not c.disc:
            g, e = fit(*G, 30)
            self.gog = ((g * z).reshape(-1, c.PD).sum(0), e + 8)
            gp = self.film_bwd(self.lin_bwd(self.iOUT, (g * self.OG, e + 8), h, None), ch)
        full = lambda p, lo: (np.concatenate([np.zeros((B, 2, D), I64), p[0]], 1) if lo else
                              np.concatenate([p[0], np.zeros((B, N, D), I64)], 1), p[1])
        gs = full(gp, True)
        if c.mode == 0:
            gs = self.blocks_bwd(gs, tape["mid"])
        else:
            gt = tape["g"]
            gs = self.blocks_bwd(gs, tape["dec"])
            gR = (gs[0][:, 2:], gs[1])
            K = gt["Z"].shape[1]
            g24, e24 = fit(*gR, 24)
            gMz = (mm(gt["A"].transpose(0, 2, 1), g24), e24 + 15)
            gm = gadd((np.concatenate([gs[0][:, :2], np.zeros((B, K, D), I64)], 1), gs[1]),
                      (np.concatenate([np.zeros((B, 2, D), I64), gMz[0]], 1), gMz[1]))
            gm = self.blocks_bwd(gm, tape["mid"])
            gH = self.group_bwd(None, gR, (gm[0][:, 2:], gm[1]), gt)
            gs = gadd((np.concatenate([gm[0][:, :2], np.zeros((B, N, D), I64)], 1), gm[1]), full(gH, True))
        gs = self.blocks_bwd(gs, tape["enc"])
        g, e = fit(*gs, 30)
        self.gw(self.iIN, (g[:, 2:], e), tape["xin"])
        self.grads[self.iPOS] = (g[:, 2:].sum(0), e)
        ocls = (np.arange(NCLS)[None, :] == tape["cls"][:, None]).astype(I64)
        otim = (np.arange(c.NT)[None, :] == tape["j"][:, None]).astype(I64)
        self.grads[self.iCLS] = (mm(ocls.T, g[:, 0]), e)
        gtime = g[:, 1] + (g[:, 2:].sum(1) if c.tadd else 0)
        self.grads[self.iTIME] = (mm(otim.T, gtime), e)

    # -------------------------------------------------------------- training

    def precond(self):
        """EDM's c_skip = t / (t^2 + (1-t)^2) (the best linear shrink, data and noise of one std) and
        c_out = (1-t) / sqrt(t^2 + (1-t)^2) (the residual's std), Q15, per time level."""
        c = self.c
        j = np.arange(c.NT, dtype=I64)
        den = j * j + (c.NT - j) ** 2
        cs = rdiv((j * c.NT) << 15, den)
        co = rdiv((c.NT - j) << 25, isqrt(den << 20))
        return cs, co

    def weights(self, j):
        """1 / (1 - t)^2 = NT^2 / (NT - j)^2, Q8."""
        c = self.c
        return ((c.NT * c.NT) << 8) // ((c.NT - j) ** 2)

    # -------------------------------------------------------------- masked discrete diffusion (disc=1)

    def masked_count(self, j):
        """tokens masked at time level j: max(1, N (NT - j) / NT) (all at j = 0); 0 past the last level."""
        c = self.c
        return np.where(j >= c.NT, 0, np.maximum(1, (c.N * (c.NT - j)) // c.NT))

    def disc_input(self, idx, msk):
        """pixel colour indices (B, N, PP) and the token mask (B, N) -> one-hot inputs x 64 (B, N, PP (NPAL + 1)).
        text: each byte's 6 balanced trits of (byte - 128) and a mask trit, x 64 (masked: 0 trits, mask 1)."""
        if self.c.text:
            m = np.broadcast_to(msk[:, :, None], idx.shape)
            tc = trit_code(idx - 128, 6) * (1 - m)[..., None]
            return np.concatenate([tc, m[..., None]], -1).reshape(idx.shape[0], idx.shape[1], -1) * 64
        v = np.where(msk[:, :, None] > 0, NPAL, idx)
        return (v[..., None] == np.arange(NPAL + 1)).astype(I64).reshape(idx.shape[0], idx.shape[1], -1) * 64

    def text_idx(self, starts):
        """the windows of GS lines from line `starts` (B,) as tokens (B, N, PP)."""
        c = self.c
        GS = c.IMG // c.PS
        return self.lines[starts[:, None] + np.arange(GS)].reshape(len(starts), c.N, c.PP)

    def disc_batch(self, idx, j, ctr):
        c = self.c
        keys = rand32((c.B, c.N), c.seed, ctr)
        ar = np.arange(c.N)
        rank = ((keys[:, None, :] > keys[:, :, None]) | ((keys[:, None, :] == keys[:, :, None]) &
                                                          (ar[None, :] < ar[:, None])[None])).sum(-1)
        msk = (rank < self.masked_count(j)[:, None]).astype(I64)
        return self.disc_input(idx, msk), idx, msk

    def readout(self, z, idx, msk, j):
        """masked-token cross-entropy: (G for z (Q24 p - one-hot, x the weight Q8, exponent 48 - ZS), correct pixels,
        sum of p[target] (Q24), masked pixels)."""
        c = self.c
        B = len(j)
        zz = z.reshape(B, c.N, c.PP, c.V)
        l = (zz - zz.max(-1, keepdims=True)) << c.ZS
        e = iexp(l)
        S = e.sum(-1, keepdims=True)
        p = ((e << 24) + S // 2) // S
        y = (idx[..., None] == np.arange(c.V)).astype(I64)
        w = np.minimum((c.NT << 8) // (c.NT - j), c.wcap << 8)
        mw = msk * w[:, None]
        G = ((p - (y << 24)) * mw[:, :, None, None]).reshape(B, c.N, c.PDout)
        m4 = np.broadcast_to(msk[:, :, None], idx.shape)
        correct = int(((zz.argmax(-1) == idx) * m4).sum())
        pb = (p * y).sum(-1)
        pt = int((pb * m4).sum())
        # the masked bytes' cross-entropy in bits (Q10) per example, x N / (masked tokens): summed over the examples
        # of a validation batch whose levels are spread evenly, the discrete diffusion bound on the bits per token
        ce = (((24 << 10) - log2q10(np.maximum(pb, 1))) * m4).sum((1, 2))
        bnd = int((ce * c.N // np.maximum(msk.sum(1), 1)).sum())
        return (G, 48 - c.ZS), correct, pt, int(m4.sum()), p, bnd

    def train_batch(self, ctr):
        c = self.c
        if c.text:
            idx = self.text_idx(rand32((c.B,), c.seed, ctr) % (self.ntr - c.IMG // c.PS + 1))
            cls = np.zeros(c.B, I64)
            j = rand32((c.B,), c.seed, ctr + 1) % c.NT
            xin, idx, msk = self.disc_batch(idx, j, ctr + 2)
            return xin, cls, j, idx, None, msk
        if c.disc:
            img, cls, lab = images(c.B, c.IMG, c.seed, ctr)
            j = rand32((c.B,), c.seed, ctr + 1) % c.NT
            xin, idx, msk = self.disc_batch(patchify(colour_index(img)[..., None], c.PS), j, ctr + 2)
            return xin, cls, j, idx, lab, msk
        img, cls, lab = images(c.B, c.IMG, c.seed, ctr)
        x = patchify(img, c.PS)
        j = rand32((c.B,), c.seed, ctr + 1) % c.NT
        eps = noise(x.shape, c.seed, ctr + 2)
        xt = (j[:, None, None] * x + (c.NT - j)[:, None, None] * eps + c.NT // 2) // c.NT
        return xt, cls, j, x, lab

    def step(self, ctr):
        c = self.c
        bt = self.train_batch(ctr)
        xt, cls, j, x = bt[:4]
        xhat, tape = self.forward(xt, j, cls)
        if c.disc:
            G, correct, pt, cnt, _, _ = self.readout(xhat, x, bt[5], j)
            self.backward(tape, G)
        else:
            wq = self.weights(j)[:, None, None]
            d = xhat - x
            self.backward(tape, (d * wq, 8))
        for i in range(len(self.W)):
            if i in self.grads:
                g, _ = fit(*self.grads[i], 30)
                if c.wq:
                    PR.update(self.pst[i], g, self.lrnow, self.lrnow // 10, lag=False)
                    self.RW[i] = self.real(i)
                else:
                    apply_update(self.W[i], self.st[i], g, c.eta, c.gamma)
        for (slot, which), (g, e) in sorted(self.ggain.items()):
            g, _ = fit(g, e, c.gstep)
            self.G[slot, which] = np.clip(self.G[slot, which] - g, -511, 511)
        for (slot, which), (g, e) in sorted(self.gbias.items()):
            g, _ = fit(g, e, c.gstep)
            self.Bf[slot, which] = np.clip(self.Bf[slot, which] - g, -1024, 1024)
        if c.mode == 3:
            self.proto_update(tape["g"]["ac"][3], tape["g"]["lab"])
            if (self.t + 1) % 5 == 0:
                self.proto_revive()
        self.t += 1
        if c.disc:
            return correct, pt, cnt
        g, _ = fit(*self.gog, c.gstep)
        self.OG = np.clip(self.OG - g, -4096, 4096)
        return int((d * d * wq).sum()), int((d * d).sum())

    # -------------------------------------------------------------- evaluation

    def val_batch(self, i):
        c = self.c
        if c.text:
            GS = c.IMG // c.PS
            idx = self.text_idx(self.ntr + rand32((c.B,), c.seed, 9000000 + i) % (len(self.lines) - self.ntr - GS + 1))
            j = (np.arange(c.B) + i * c.B) % c.NT
            xin, idx, msk = self.disc_batch(idx, j, 9500000 + i)
            return xin, np.zeros(c.B, I64), j, idx, text_labels(idx), msk
        img, cls, lab = images(c.B, c.IMG, c.seed, 9000000 + i)
        x = patchify(img, c.PS)
        j = (np.arange(c.B) + i * c.B) % c.NT
        if c.disc:
            xin, idx, msk = self.disc_batch(patchify(colour_index(img)[..., None], c.PS), j, 9500000 + i)
            return xin, cls, j, idx, patch_labels(lab, c.PS), msk
        eps = noise(x.shape, c.seed, 9500000 + i)
        xt = (j[:, None, None] * x + (c.NT - j)[:, None, None] * eps + c.NT // 2) // c.NT
        return xt, cls, j, x, patch_labels(lab, c.PS)

    def evaluate(self, i):
        """(weighted loss sum (Q8 weights), squared error sum, groups sum, purity sum (tokens), token-blocks sum)."""
        c = self.c
        bt = self.val_batch(i)
        xt, cls, j, x, pl = bt[:5]
        xhat, tape = self.forward(xt, j, cls)
        if c.disc:
            _, wl, se, cnt, _, bnd = self.readout(xhat, x, bt[5], j)     # correct, sum p[target]; masked pixels
        else:
            d = xhat - x
            wl = int((d * d * self.weights(j)[:, None, None]).sum())
            se = int((d * d).sum())
            cnt = bnd = 0
        if c.mode == 0:
            return wl, se, c.B * c.N, c.B * c.N, c.B * (c.NB + c.NM * (c.loop - 1)) * c.L, cnt, bnd
        gt = tape["g"]
        ol = (pl[:, :, None] == np.arange(3)[None, None, :]).astype(I64)
        pc = mm(gt["Mem"].transpose(0, 2, 1), ol)                                     # (B, K, 3)
        pur = int(pc.max(-1).sum())
        Kb = gt["Kb"]
        tb = int(c.B * (c.NE + c.ND) * c.L + c.NM * c.loop * (Kb + 2).sum())
        return wl, se, int(Kb.sum()), pur, tb, cnt, bnd

    def disc_sample(self, ctr, st=0, order=0):
        """B samples (classes 0, 1, 2, 3, 0, ...) from all-masked, NT steps: each step samples every masked pixel
        from p (Q24, by a uniform 24-bit draw against the cumulative probabilities) and unmasks the tokens with the
        largest sum of their pixels' p, down to the next level's masked count. Returns colour indices (B, IMG, IMG)."""
        c = self.c
        cls = np.arange(c.B) % NCLS * (1 - c.text)
        V = c.V
        idx = np.zeros((c.B, c.N, c.PP), I64)
        msk = np.ones((c.B, c.N), I64)
        tri = np.triu(np.ones((V, V), I64))
        NS = c.nsteps
        mc = lambda s: 0 if s >= NS else max(1, c.N * (NS - s) // NS)       # masked before step s
        for s in range(NS):
            jj = np.full(c.B, s * c.NT // NS, I64)
            z, _ = self.forward(self.disc_input(idx, msk), jj, cls)
            zz = z.reshape(c.B, c.N, c.PP, V)
            ste = st if st < 3 else (0 if s < NS // 4 else 2)          # st 3: 1, then 1/4 after a quarter
            e = iexp((zz - zz.max(-1, keepdims=True)) << (c.ZS + ste))      # temperature 2^-ste
            S = e.sum(-1, keepdims=True)
            p = ((e << 24) + S // 2) // S
            u = rand32((c.B, c.N, c.PP), c.seed, ctr + 1 + s) >> 8
            ch = np.minimum((mm(p, tri) <= u[..., None]).sum(-1), V - 1)
            conf = (p * (ch[..., None] == np.arange(V))).sum((-1, -2))
            if order:                                            # random order, as training masks
                conf = rand32((c.B, c.N), c.seed, ctr + 1000 + s)
            conf = np.where(msk > 0, conf, -1)
            k = mc(s) - mc(s + 1)
            top = np.argsort(-conf, axis=1, kind="stable")[:, :k]               # top k, ties to the lower index
            new = np.zeros((c.B, c.N), I64)
            np.put_along_axis(new, top, 1, axis=1)
            idx = np.where(new[..., None] > 0, ch, idx)
            msk = msk * (1 - new)
        if c.text:
            return idx.reshape(c.B, c.IMG // c.PS, -1)                          # (B, lines, bytes)
        return unpatchify(idx[..., None], c.PS, 1)[..., 0]

    def sample(self, ctr):
        """B samples (classes 0, 1, 2, 3, 0, ...) by NT Euler steps; (patches, mean palette distance Q0)."""
        c = self.c
        cls = np.arange(c.B) % NCLS
        x = noise((c.B, c.N, c.PD), c.seed, ctr)
        for j in range(c.NT):
            jj = np.full(c.B, j, I64)
            xhat, _ = self.forward(x, jj, cls)
            k = c.NT - j
            x = x + (2 * (xhat - x) + k) // (2 * k)
        x = np.clip(x, -127, 127)
        px = unpatchify(x, c.PS, c.C).reshape(-1, 3)
        dist = ((px[:, None, :] - PAL[None]) ** 2).sum(-1).min(-1)
        return x, int(dist.sum()) // (3 * len(dist))


# ------------------------------------------------------------------ the run (the lines examples/hit_int.tern prints)


def text_report(net, neval, log):
    """text: the masked accuracy per level, two validation windows with their groups, samples as text."""
    c = net.c
    GS = c.IMG // c.PS
    if c.levels:
        cor = np.zeros(c.NT, I64)
        cnt = np.zeros(c.NT, I64)
        for i in range(neval):
            bt = net.val_batch(i)
            z, _ = net.forward(bt[0], bt[2], bt[1])
            hit = (z.reshape(c.B, c.N, c.PP, c.V).argmax(-1) == bt[3]) * bt[5][:, :, None]
            for b in range(c.B):
                cor[bt[2][b]] += int(hit[b].sum())
                cnt[bt[2][b]] += int(bt[5][b].sum()) * c.PP
        log("levels: " + " ".join(str(int(cor[k]) * 1000 // max(int(cnt[k]), 1)) for k in range(c.NT)))
    if c.mode != 0:                     # the input at level 3 NT / 4 (masked bytes _) and each token's group letter
        bt = net.val_batch(0)
        jj = np.full(c.B, c.NT * 3 // 4, I64)
        xin, idx, msk = net.disc_batch(bt[3], jj, 9500000)
        _, tape = net.forward(xin, jj, bt[1])
        gid = tape["g"]["Mem"].argmax(-1)                                          # (B, N)
        for b in range(2):
            log(f"groups {b}:")
            shown = np.where(np.broadcast_to(msk[b][:, None], idx[b].shape) > 0, 95, idx[b]).reshape(GS, -1)
            letters = np.repeat(gid[b] % 26 + 97, c.PP).reshape(GS, -1)
            for r in range(GS):
                log("|" + render(shown[r]) + "|")
                log("|" + "".join(chr(v) for v in letters[r].tolist()) + "|")
    for order in range(2):
        for st in (0, 2):
            smp = net.disc_sample(9900000, st, order)
            log(f"sample {'random' if order else 'confident'} T{st}:")
            for b in range(2):
                for r in range(GS):
                    log("|" + render(smp[b, r]) + "|")


def run(c, steps, every, neval=2, log=print):
    net = IntHiT(c)
    log(f"hit_int: mode {c.mode} D {c.D} H {c.H} F {c.F} NE {c.NE} NM {c.NM} ND {c.ND} N {c.N} PD {c.PD} r {c.r} "
        f"B {c.B} NT {c.NT} seed {c.seed}")
    if c.mode == 1:
        net.calibrate(c.ncal)
        log(f"calibrate: tau {net.tau}")
    net.t = c.start
    if c.mode == 3:
        net.init_protos()
        log(f"prototypes: {c.KP}")
    P = c.N * c.PD
    tl = tn = 0
    tr = [0, 0, 0]
    total = c.total or c.start + steps
    warmup = c.warmup if c.warmup >= 0 else total // 20
    for t in range(c.start, c.start + steps):
        if c.sched:
            net.lrnow = c.lr * lr_sched(t, total, warmup) // 65536
        out = net.step(1000 + 4 * t * (1 - c.overfit))
        if c.disc:
            tr = [a + b for a, b in zip(tr, out)]
        else:
            tl, tn = tl + out[0], tn + 1
        if (t + 1) % every == 0:
            ev = [net.evaluate(i) for i in range(neval)]
            tot = [sum(v[k] for v in ev) for k in range(7)]
            n = neval * c.B
            if c.text:
                log(f"step {t + 1}: train acc {tr[0] * 1000 // tr[2]} val acc {tot[0] * 1000 // tot[5]} "
                    f"bpb {tot[6] * 1000 // (n * c.N * c.PP << 10)} "
                    f"groups {tot[2] * 1000 // (n * c.N)} purity {tot[3] * 1000 // (n * c.N)} tokblocks {tot[4] // n}")
                tr = [0, 0, 0]
                continue
            if c.disc:
                log(f"step {t + 1}: train acc {tr[0] * 1000 // tr[2]} p {tr[1] * 1000 // (tr[2] << 24)} "
                    f"val acc {tot[0] * 1000 // tot[5]} p {tot[1] * 1000 // (tot[5] << 24)} "
                    f"groups {tot[2] * 1000 // (n * c.N)} purity {tot[3] * 1000 // (n * c.N)} tokblocks {tot[4] // n}")
                tr = [0, 0, 0]
                continue
            log(f"step {t + 1}: train loss {tl * 1000 // (tn * c.B * P * 4096 * 256)} "
                f"val loss {tot[0] * 1000 // (n * P * 4096 * 256)} mse {tot[1] * 1000 // (n * P * 4096)} "
                f"groups {tot[2] * 1000 // (n * c.N)} purity {tot[3] * 1000 // (n * c.N)} "
                f"tokblocks {tot[4] // n}")
            tl = tn = 0
    if c.text:
        text_report(net, neval, log)
        return net
    if c.disc:
        da, dc = image_stats(np.concatenate([colour_index(images(c.B, c.IMG, c.seed, 9000000 + i)[0])
                                             for i in range(neval)]))
        if c.levels:
            cor = np.zeros(c.NT, I64)
            cnt = np.zeros(c.NT, I64)
            for i in range(neval):
                bt = net.val_batch(i)
                z, _ = net.forward(bt[0], bt[2], bt[1])
                hit = (z.reshape(c.B, c.N, c.PP, NPAL).argmax(-1) == bt[3]) * bt[5][:, :, None]
                for b in range(c.B):
                    cor[bt[2][b]] += int(hit[b].sum())
                    cnt[bt[2][b]] += int(bt[5][b].sum()) * c.PP
            log("levels: " + " ".join(str(int(cor[k]) * 1000 // max(int(cnt[k]), 1)) for k in range(c.NT)))
        log(f"data: agree {da} colours {dc}")
        for order in range(2):
            for st in range(4):
                sa, sc = image_stats(net.disc_sample(9900000, st, order))
                log(f"sample {'random' if order else 'confident'} T{st}: agree {sa} colours {sc}")
        return net
    if c.levels:
        wl = np.zeros(c.NT, object)
        cn = np.zeros(c.NT, I64)
        for i in range(neval):
            xt, cls, j, x, _ = net.val_batch(i)
            xhat, _ = net.forward(xt, j, cls)
            per = ((xhat - x) ** 2).reshape(c.B, -1).sum(1) * net.weights(j)
            for b in range(c.B):
                wl[j[b]] += int(per[b])
                cn[j[b]] += 1
        log("levels: " + " ".join(str(int(wl[k]) * 1000 // (max(int(cn[k]), 1) * P * 4096 * 256)) for k in range(c.NT)))
    _, pd = net.sample(9900000)
    log(f"sample: palette distance {pd}")
    return net


if __name__ == "__main__":
    import sys

    kw = {}
    steps, every, neval = 200, 50, 2
    for a in sys.argv[1:]:
        k, v = a.split("=")
        if k == "steps":
            steps = int(v)
        elif k == "every":
            every = int(v)
        elif k == "neval":
            neval = int(v)
        else:
            kw[k] = v if k == "corpus" else int(v)
    run(Config(**kw), steps, every, neval)
