"""Integer-only update of the non-ternary parameters: the exact reference (docs/integer_params.md).

The ternary BitLinear weights are stepped by the integer trit rule (docs/integer_update.md,
tern/trainops.py). This module trains everything else with integer state only:

    embedding / tied head   int8 E (rows x cols) + per-row scale e (Q32 int):  real = E * e / 2^32
    norm gains              int32 Q16:  real = G / 2^16
    BitLinear scales        int32 Q24:  real = W / 2^24

with one of two rules (phase2/train_intparams.py simulates both, plus the alternatives):

    "sr"    stateless normalized SGD with stochastic rounding (the chosen rule: matches fp32
            AdamW at 1M tokens on the 100m preset with ~1 byte of state per parameter)
    "srm"   "sr" with momentum: m = m + (z - m) / 8 on the normalized gradient z (int16 Q11, stochastic
            rounding from 3 bits of the step's hash), the step lr m (the integer hybrid trainer's rule,
            tern/intref_hybrid.py: momentum closes its gap to AdamW, docs/integer_hybrid.md)
    "lion"  2-trit momentum m (-4..4, one level = 1/eta_m of a normalized gradient), sign step
    "lionm" the same sign rule on srm's momentum format (int16 Q11 in normalized-gradient units, stochastically
            rounded with the step hash's high 16 bits): dir = sign(b1 m + (1 - b1) z), m' = b2 m + (1 - b2) z, the
            step dir * L. The integer hybrid trainer's rule=lion (examples/int_params.tern update_m).

The gradient G is any integer array (its unit does not matter: it is normalized). The normalizer
is the trit rule's (running mean of G^2 with beta = 1 - 2^-7, bias weight c, lag of one step,
step 1 folds itself in first), or with lag = False the same running mean including this step's G
(MLX's normalizer: |z| <= 2^16 / sqrt(1 - beta) = 11.3 2^16 however large G is); for the embedding
it is kept per row (one r2 per row, shared c). gmul (Q16, <= 2^16) multiplies G first,
G = rshr(G gmul, 16): a global gradient clip factor computed by the caller.

Per element (flat index i; rows of the embedding are renormalized by powers of two):

    z    = sat32((G * K) >> S)                 normalized gradient * eta / 2^16 (Q16)
    lion:
      c   = B1 * m * 2^16 + (2^16 - B1) * z    (Q32)          dir = sign(c)
      vm  = B2 * m * 2^16 + (2^16 - B2) * z    (Q32)
      m'  = clip((vm + (h >> 17 << 17)) >> 32, -4, 4)          stochastic rounding
      d   = dir * L                            step in Q16 LSBs
    sr:
      d   = (z * L) >> 16                      (eta = 2^16, so z = g_hat in Q16)
    v    = (P << 16) - d - ((P * lrwd) >> 16)  new value in Q16 LSBs (lrwd: lr*wd in Q32)
    P'   = (v + (h & 0xFFFF)) >> 16            stochastic rounding, then clip

where h = lowbias32((i + key) mod 2^32), key = the trit rule's per-step key, and the step size
in Q16 LSBs is L = lr << (f - 16) for a Qf fixed-point tensor and L_r = (lr << 16) // e_r for an
embedding row (lr in Q32). Embedding row r is halved when max |v| > 127 * 2^16 (then
P' = (v + (h & 0x1FFFF)) >> 17 and e_r <<= 1), and doubled when its new max |P'| is in 1..31
(P' <<= 1, e_r >>= 1).

Everything is numpy int64 or Python int (exact); intermediate bounds are asserted.
"""

import math

import numpy as np

from .intref_update import BETA_SHIFT, M32, lowbias32

ONE = 1 << 16
MLEV = 4  # momentum levels -4..4 (two balanced trits)
QMAX8 = 127
F_GAIN, F_SCALE, F_E = 16, 24, 32
I32 = (1 << 31) - 1


def sat32(a):
    return np.clip(a, -(1 << 31), I32)


class Normalizer:
    """Running mean square of the gradient (trit-rule normalizer), per tensor or per row."""

    def __init__(self, n_groups):
        self.r2 = [0] * n_groups  # Q8, Python ints (G^2 sums exceed 64 bits)
        self.c = 0  # bias weight, Q32

    def msq(self, G):
        """Per-group mean square, Q8 (exact, Python ints)."""
        n = G.shape[-1]
        if np.abs(G).max(initial=0) < 1 << 26 and n <= 1 << 10:  # fast path: the sum fits int64 exactly
            return [(int(s) << 8) // n for s in (G * G).sum(axis=-1).reshape(-1)]
        sums = (G.astype(object) ** 2).sum(axis=-1).reshape(-1)
        return [(int(s) << 8) // n for s in sums]

    def fold(self, msq):
        self.r2 = [r - (r >> BETA_SHIFT) + (m >> BETA_SHIFT) for r, m in zip(self.r2, msq)]
        self.c = self.c - (self.c >> BETA_SHIFT) + ((1 << 32) >> BETA_SHIFT)

    def mult(self, eta):
        """(K, S) per group: (G * K) >> S ~= eta * G / rms (Q16 when eta is Q16)."""
        out = []
        for r2 in self.r2:
            rhat = (r2 << 32) // self.c if self.c else 0
            rms = math.isqrt(rhat << 8)
            K = S = 0
            if rms and eta:
                for S in range(62, -1, -1):
                    k = (eta << (S + 8)) // rms
                    if k < 1 << 31:
                        K = k
                        break
            out.append((K, S))
        return out


class ParamState:
    """One non-ternary tensor: integer value(s), rule state, normalizer, PRNG seed.

    kind "embed": P int8 (rows x cols), e int64 per row (Q32). kind "fixed": P int32 Qf, any shape.
    """

    def __init__(self, P, seed, rule="sr", f=None, e=None, qmax=127, ebits=F_E):
        if rule not in ("lion", "lionm", "sr", "srm"):
            raise ValueError(f"rule {rule!r}")
        self.P = np.array(P, dtype=np.int64)
        self.rule, self.seed = rule, seed & ((1 << 64) - 1)
        self.kind = "embed" if e is not None else "fixed"
        # rows of qmax-bounded integers with a per-row scale e (real = P e / 2^ebits): the int8 embedding
        # (qmax 127, ebits 32), or the int16 master weights of the integer hybrid (qmax 32512 = 127 * 256,
        # ebits 40: the forward's int8 copy rshr(P, 8) has the scale e in Q32; tern/intref_hybrid.py)
        self.qmax, self.ebits = qmax, ebits
        if self.kind == "embed":
            if self.P.ndim != 2 or np.abs(self.P).max(initial=0) > qmax:
                raise ValueError("embedding: int8 rows x cols")
            self.e = np.array(e, dtype=np.int64)
            if self.e.shape != (self.P.shape[0],) or (self.e <= 0).any():
                raise ValueError("embedding: one positive scale per row")
        else:
            if f is None or not 16 <= f <= 40:
                raise ValueError("fixed point: 16 <= f <= 40")
            self.f = f
        # momentum: 2 trits (lion), int16 Q11 normalized-gradient units (srm); unused by "sr"
        self.m = np.zeros(self.P.shape, np.int16 if rule in ("srm", "lionm") else np.int8)
        self.norm = Normalizer(self.P.shape[0] if self.kind == "embed" else 1)
        self.t = 0
        self.n_clip = self.n_up = self.n_down = 0


def quantize_embedding(w):
    """Offline (float -> int8 + Q32 per-row scale), as intref.quantize_model."""
    w = np.asarray(w, dtype=np.float64)
    rmax = np.maximum(np.abs(w).max(axis=1), 1e-12)
    e = np.maximum(np.round(rmax / QMAX8 * 2.0**F_E), 1).astype(np.int64)
    P = np.clip(np.round(w / (e[:, None] / 2.0**F_E)), -QMAX8, QMAX8).astype(np.int64)
    return P, e


def step_key(seed, t):
    return lowbias32((seed & M32) ^ lowbias32(t & M32)) ^ (seed >> 32)


def hashes(n, key):
    idx = (np.arange(n, dtype=np.uint64) & np.uint64(M32)).astype(np.uint32)
    return lowbias32(idx + np.uint32(key)).astype(np.int64)


def update(st, G, lr, lrwd=0, eta=1 << 17, b1=58982, b2=64881, lag=True, gmul=ONE, lazy=None):
    """One step of `st` from the integer gradient G (same shape as st.P). Mutates st.

    lr:   step size in Q32 (lr * 2^32); lrwd: lr * weight decay in Q32 (applied as decoupled decay).
    lion: eta = 1/q in Q16 (q = momentum level size in normalized-gradient units; 2^17 means q = 0.5),
          b1, b2 = beta1, beta2 in Q16. sr ignores eta / b1 / b2 (it uses eta = 2^16).
    lag:  True: the normalizer lags one step (the trit rule's); False: it includes this step.
    gmul: Q16 multiplier in [0, 2^16] applied to G first (G = rshr(G gmul, 16)): global gradient clipping.
    lazy: None, or (embedding) a bool per row: the lazy rule (the integer hybrid's elazy=1, a semantic change): a row
          not in it is not stepped (its values, momentum and scale stay, its clips are not counted); the normalizer
          folds every row as without it (the caller passes a G that is 0 on those rows).
    """
    G = np.asarray(G, dtype=np.int64)
    if G.shape != st.P.shape:
        raise ValueError(f"gradient shape {G.shape}, parameter {st.P.shape}")
    if np.abs(G).max(initial=0) >= 1 << 31:
        raise ValueError("gradient must fit int32")
    if not (0 <= lr < 1 << 31 and 0 <= lrwd < 1 << 31 and 0 < eta < 1 << 31 and 0 <= b1 <= ONE and 0 <= b2 <= ONE
            and 0 <= gmul <= ONE):
        raise ValueError("hyper-parameter out of range")
    if gmul != ONE:
        G = (G * gmul + (1 << 15)) >> 16  # rshr(G gmul, 16)
    eta = eta if st.rule == "lion" else ONE
    emb = st.kind == "embed"
    rows = st.P.shape[0] if emb else 1
    Gr = G.reshape(rows, -1)
    P = st.P.reshape(rows, -1)

    msq = st.norm.msq(Gr)
    st.t += 1
    if st.t == 1 or not lag:
        st.norm.fold(msq)
    KS = st.norm.mult(eta)
    K = np.array([k for k, _ in KS], dtype=np.int64)[:, None]
    S = np.array([s for _, s in KS], dtype=np.int64)[:, None]
    z = sat32((Gr * K) >> S)  # |G * K| < 2^62

    if emb and st.qmax != QMAX8:  # the wide master (intref_hybrid): steps beyond 2^15 LSBs are clamped
        L = np.minimum((lr << (16 + st.ebits - F_E)) // st.e[:, None], I32)
    elif emb:
        L = (lr << 16) // st.e[:, None]
    else:
        L = np.full((1, 1), lr << (st.f - 16), dtype=np.int64)
    if (L >= 1 << 31).any():
        raise ValueError("step size too large: lr * 2^f (or lr / e) must be < 2^15 LSBs")

    h = hashes(G.size, step_key(st.seed, st.t)).reshape(rows, -1)
    if st.rule == "lion":
        m = st.m.reshape(rows, -1).astype(np.int64)
        c = b1 * m * ONE + (ONE - b1) * z
        vm = b2 * m * ONE + (ONE - b2) * z
        m_new = np.clip((vm + ((h >> 17) << 17)) >> 32, -MLEV, MLEV)
        d = np.sign(c) * L
    elif st.rule == "lionm":  # lion on srm's momentum format (int16 Q11), stochastically rounded with h >> 16
        zq = np.clip((z + 16) >> 5, -32767, 32767)
        m = st.m.reshape(rows, -1).astype(np.int64)
        m_new = np.clip((b2 * m + (ONE - b2) * zq + (h >> 16)) >> 16, -32767, 32767)
        d = np.sign(b1 * m + (ONE - b1) * zq) * L
    elif st.rule == "srm":  # momentum 7/8 on the normalized gradient, int16 Q11, stochastically rounded (3 bits)
        zq = np.clip((z + 16) >> 5, -32767, 32767)
        m = st.m.reshape(rows, -1).astype(np.int64)
        m_new = np.clip(m + ((zq - m + ((h >> 16) & 7)) >> 3), -32767, 32767)
        d = (m_new * L) >> 11
    else:
        m_new = None
        d = (z * L) >> 16
    v = (P << 16) - d - ((P * lrwd) >> 16)

    e_old = st.e if emb else None
    if emb:
        vmax = np.abs(v).max(axis=1)
        up = vmax > (st.qmax << 16)
        Pn = np.where(up[:, None], (v + (h & 0x1FFFF)) >> 17, (v + (h & 0xFFFF)) >> 16)
        st.e = np.where(up, st.e << 1, st.e)
        pmax = np.abs(Pn).max(axis=1)
        down = ~up & (pmax > 0) & (pmax < st.qmax // 4 + 1) & (st.e > 1)
        Pn = np.where(down[:, None], Pn << 1, Pn)
        st.e = np.where(down, st.e >> 1, st.e)
        st.n_up += int(up.sum())
        st.n_down += int(down.sum())
        lim = st.qmax
    else:
        Pn = (v + (h & 0xFFFF)) >> 16
        lim = I32
    clipped = np.abs(Pn) > lim
    Pn = np.clip(Pn, -lim, lim)
    if lazy is not None:                              # (the lazy rule: the other rows as they were)
        assert emb, "lazy: an embedding's rows"
        keep = np.asarray(lazy, bool).reshape(-1, 1)
        assert keep.shape[0] == rows and not np.abs(Gr[~keep[:, 0]]).any(), "lazy: G is 0 off its rows"
        clipped &= keep
        Pn = np.where(keep, Pn, P)
        st.e = np.where(keep[:, 0], st.e, e_old)
        if m_new is not None:
            m_new = np.where(keep, m_new, st.m.reshape(rows, -1))
    if emb and (st.e >= 1 << 40).any():
        raise ValueError("embedding row scale overflow")
    st.n_clip += int(clipped.sum())
    st.P = Pn.reshape(st.P.shape)
    if m_new is not None:
        st.m = m_new.astype(st.m.dtype).reshape(st.P.shape)
    if st.t >= 2 and lag:
        st.norm.fold(msq)
    return int(clipped.sum())


def real(st):
    """Float view for measurement only."""
    if st.kind == "embed":
        return st.P * (st.e[:, None] / 2.0**st.ebits)
    return st.P / 2.0**st.f


def state_bits(st):
    """Persistent bits: values, momentum (2 trits = log2 9 bits, lion only), per-row scale and normalizer."""
    n = st.P.size
    bits = n * (8 if st.kind == "embed" else 32)
    if st.rule == "lion":
        bits += n * math.log2(9)
    groups = len(st.norm.r2)
    bits += groups * 128 + 64 + 64 + 64  # r2 (u128) per group, c, t, seed
    if st.kind == "embed":
        bits += st.P.shape[0] * 64  # e (Q32 int)
    return bits
