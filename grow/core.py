"""Function-preserving growth of an integer hybrid checkpoint (RUN/step_NNNNN of examples/hybrid_int_train.tern):
depth, FFN width, and residual width with more heads (widen_d: exact through the cfg's base width D0, docs/grow.md).

Depth: new layers whose output projections are zero (attention W_o and the FFN cube C: int16 masters P = 0), so
x_m = x + 0 and x' = x_m + 0 exactly: the residual stream passes the layer unchanged and every logit is the source's,
bit for bit. Their input side (gains, W_qkv, W_xy) is a copy of a neighbouring layer ("duplicate, then zero the
outputs") or a row-wise shuffle of it, so the zero outputs get a gradient at the first step (dW_o = dY a_o (x) o8,
dC = dY a_xy (x) xy16 are nonzero) and the inputs from the step their outputs move off zero.

FFN width F -> F2 (more triadic code units per half, F2 <= 90): the new rows of W_xy are zero, so their projections
p are exactly 0, the codes' absmax and l2 norm (n = isqrt(sum p^2 + eps)) of each half are unchanged, the old codes
and units ac are the same integers, every pair code that reads a new unit is 0, and the cube's sum over the F2^2
pairs equals the old one. The new columns of C are nonzero (entries sampled from the row's own, so the row scale e
stays valid), which gives the zero W_xy rows a gradient (dXY through C, then the codes' backward: dp = dc Rn for a unit
with p = 0). The other way round (new W_xy rows nonzero, new C columns zero) is not exact: a nonzero p changes its
half's absmax and norm, so every old code of that half.

Every zero row keeps a positive row scale (a neighbour's e): the rule (tern/intref_params.py update) refuses e <= 0,
skips the row renormalization of an all-zero row (pmax > 0 is required) and gives the master a step of lr in real
units at once (L = lr 2^24 / e); the int8 copy the products read follows once |P| >= 128, helped by the renormalization
that doubles P (and halves e) while |P| < 8129.

Optimizer state (opt="keep"): the source tensors keep their momentum and rule states (renamed with their layer),
new tensors get a fresh one (momentum 0, r2 0, c 0, t 0: what the trainer gives a new run), new rows of a widened
W_xy get momentum 0 and the mean r2 of their half's rows (so their first normalized steps have the size of the
others' instead of 2^3.5 times it); widened C rows keep r2, their new entries momentum 0. opt="reset": every tensor
fresh. The trainer's from=OUT from_opt=1 or branch=OUT reads them; from=OUT alone resets all of it anyway.

A two-level head (cfg NG > 0, docs/integer_hybrid.md "Two-level head"): the group scorer grp (NG x D) widens as E does
(its new columns zero: they read the final norm's new dims, which are 0) and the map groups.npy is copied, so the group
scores are the source's too.

Local / global attention (the source's window.npy: [S, W(l, h)...], docs/integer_hybrid.md "Local / global attention"):
a source layer keeps its heads' windows; a new layer takes its source layer's (its input side is a copy of that layer;
new_window=W instead: every head of every new layer W, 0 global); a widened layer's new heads take the layer's largest
window (local if any of its heads is; their output is 0, so any window is exact). The sinks S are kept. The grown
layout goes to NEWRUN/window.npy (the trainer, eval and the decoders read it there); every logit is the source's.

The training features the trainer keeps in files next to the parameters (docs/grow.md "Training features"): a trit E's
update state (etrit=1: E.tacc / E.tst / E.tr2hi / E.tr2lo, the accumulators widened with zero columns as E), the run
files of quantized queries (qlevels.npy) and YaRN (rope.npy) with the tokenizer and the schedule, and a resume dir's
block-diffusion loss sums (recent_d / recent_dn). cfg.npy entries past the ones this module knows are carried as they
are (grown_cfg_vec).
"""

import os
import shutil

import numpy as np

from tern import intref_hybrid as H

I64 = np.int64
KINDS = ("ga", "qkv", "o", "gm", "xy", "C")
GAINS = ("ga", "gm")
# a resume_NNNNN dir's driver state (the data PRNG, step; mixed=: the diffusion steps' loss sums)
CARRY = ("state.npy", "recent.npy", "recent_n.npy", "recent_d.npy", "recent_dn.npy")
# the run's files (the checkpoint dir's first, as the trainer's run_file reads them), copied into the new run dir: the
# chat's tokenizer, branch='s schedule, quantized queries (qlevels=: [L]), YaRN's RoPE (rope.npy: [T0, L]) and the
# global heads' RoPE (rope_glob.npy: [mode, theta]); each is read on a resume / branch= / from= / eval and by the
# decoders, so the grown run computes what the source did (new heads of a layer follow the layer's windows: grown_window)
RUN_FILES = ("tokenizer.json", "sched.npy", "qlevels.npy", "rope.npy", "rope_glob.npy")
# a trit E's update state (etrit=1; examples/hybrid_int_train.tern save_etrit): the accumulators (V, D) int8, the
# scalars [t flips rms K S c frac] and the running mean square r2 split at 2^62
ETRIT = ("E.tacc", "E.tst", "E.tr2hi", "E.tr2lo")
# cfg.npy's entries this module grows (V D NL H F KVQ B T CQ DI D0 NG); the ones after them (a later model change,
# e.g. a future model option) are carried unchanged by grown_cfg_vec. A per-layer entry would have to be remapped
# through the layer plan (layer_sources) instead, as the attention windows (window.npy, not cfg.npy) are: grown_window.
KNOWN_CFG = 12


# ------------------------------------------------------------------ checkpoint files

class Ten:
    """One tensor of a checkpoint: P (int16 master (rows, cols) or Q16 gain (D,)), e (row scales; None for a gain),
    and the rule state: m (int16 momentum, gains (1, D)), r2 (per row, Python ints), c, t (None: no optimizer files)."""

    def __init__(self, P, e=None, m=None, r2=None, c=0, t=0):
        self.P, self.e, self.m, self.r2, self.c, self.t = P, e, m, r2, c, t

    @property
    def gain(self):
        return self.e is None

    def rows(self):
        return 1 if self.gain else self.P.shape[0]

    def fresh(self):
        """The same parameters with a new run's optimizer state."""
        shp = (1, self.P.shape[0]) if self.gain else self.P.shape
        return Ten(self.P, self.e, np.zeros(shp, np.int16), [0] * self.rows(), 0, 0)


def cfg_path(step):
    """The trainer's cfg_path: STEP/cfg.npy, else RUN/cfg.npy."""
    p = os.path.join(step, "cfg.npy")
    return p if os.path.exists(p) else os.path.join(os.path.dirname(os.path.abspath(step)), "cfg.npy")


def load_cfg(step, B=None, T=None):
    v = [int(x) for x in np.load(cfg_path(step))]
    if B is not None:
        v[6] = B
    if T is not None:
        v[7] = T
    return H.Cfg(*v)


def groups_path(step):
    """The trainer's groups_file: STEP/groups.npy, else RUN/groups.npy (None without either)."""
    for p in (os.path.join(step, "groups.npy"),
              os.path.join(os.path.dirname(os.path.abspath(step)), "groups.npy")):
        if os.path.exists(p):
            return p
    return None


def load_groups(step):
    p = groups_path(step)
    if p is None:
        raise FileNotFoundError(f"{step}: a two-level head without groups.npy")
    return np.load(p)


def run_file(step, name):
    """The trainer's run_file: STEP/name, else RUN/name (None without either)."""
    for p in (os.path.join(step, name), os.path.join(os.path.dirname(os.path.abspath(step)), name)):
        if os.path.exists(p):
            return p
    return None


def has_opt(step):
    return os.path.exists(os.path.join(step, "E.m.npy"))


def has_etrit(step):
    return all(os.path.exists(os.path.join(step, n + ".npy")) for n in ETRIT)


def read_etrit(step):
    """A trit E's update state: (acc (V, D) int8, tst [t flips rms K S c frac], r2 (a Python int))."""
    ld = lambda n: np.load(os.path.join(step, n + ".npy"))  # noqa: E731
    acc, tst = ld("E.tacc"), [int(x) for x in ld("E.tst")]
    r2 = (int(ld("E.tr2hi").reshape(-1)[0]) << 62) + int(ld("E.tr2lo").reshape(-1)[0])
    return acc, tst, r2


def write_etrit(step, acc, tst, r2):
    """In save_etrit's layout and dtypes."""
    assert acc.dtype == np.int8 and acc.ndim == 2 and len(tst) == 7
    np.save(os.path.join(step, "E.tacc.npy"), acc)
    np.save(os.path.join(step, "E.tst.npy"), np.array(tst, I64))
    np.save(os.path.join(step, "E.tr2hi.npy"), np.array([r2 >> 62], I64))
    np.save(os.path.join(step, "E.tr2lo.npy"), np.array([r2 - ((r2 >> 62) << 62)], I64))


def widen_etrit(acc, D2):
    """The accumulators of a trit E widened to D2 columns as E is (zero: a new column's trits are 0 and start with an
    empty accumulator). The scalars and r2 stay: r2 is the running mean square of E's gradient over its entries (an
    EMA of sum G^2 / (V D)), which the new columns join from the next step; the update's PRNG indexes the entries by
    row * cols + col, so the draws differ from the source's as a moved layer's do (the function is unaffected)."""
    V, D = acc.shape
    if D2 == D:
        return acc
    return np.concatenate([acc, np.zeros((V, D2 - D), np.int8)], axis=1)


def grown_cfg_vec(src, cfg2):
    """cfg.npy of the grown model: cfg2.vec(), and the source's entries past the known ones (KNOWN_CFG) after it as
    they are (with the 12 known ones written out)."""
    raw = [int(x) for x in np.load(cfg_path(src))]
    v = cfg2.vec()
    if len(raw) <= KNOWN_CFG:
        return v
    return np.array([cfg2.V, cfg2.D, cfg2.NL, cfg2.H, cfg2.F, cfg2.KVQ, cfg2.B, cfg2.T, cfg2.CQ, cfg2.DI, cfg2.D0,
                     cfg2.NG] + raw[KNOWN_CFG:], I64)


def read(step, name, gain, opt=True):
    p = os.path.join(step, name)
    P = np.load(p + ".npy")
    e = None if gain else np.load(p + ".e.npy")
    if not opt:
        return Ten(P, e, None, None)
    hi, lo = np.load(p + ".r2hi.npy"), np.load(p + ".r2lo.npy")
    c, t = (int(x) for x in np.load(p + ".ct.npy"))
    return Ten(P, e, np.load(p + ".m.npy"), [(int(h) << 62) + int(q) for h, q in zip(hi, lo)], c, t)


def write(step, name, x):
    """In examples/hybrid_int_train.tern save_state's layout and dtypes."""
    p = os.path.join(step, name)
    if x.gain:
        np.save(p + ".npy", np.asarray(x.P, I64))
    else:
        assert x.P.ndim == 2 and np.abs(x.P).max(initial=0) <= H.QMAX16
        assert (np.asarray(x.e) > 0).all() and (np.asarray(x.e) < H.E_MAX).all()
        np.save(p + ".npy", np.asarray(x.P, np.int16))
        np.save(p + ".e.npy", np.asarray(x.e, I64))
    if x.r2 is None:
        return
    np.save(p + ".m.npy", np.asarray(x.m, np.int16))
    np.save(p + ".r2hi.npy", np.array([r >> 62 for r in x.r2], I64))
    np.save(p + ".r2lo.npy", np.array([r - ((r >> 62) << 62) for r in x.r2], I64))
    np.save(p + ".ct.npy", np.array([x.c, x.t], I64))


def read_layer(step, l, opt):
    """Layer l's tensors (kind -> Ten); a gated model's output gate (cfg GATE: L.g, H x D) as kind "g"."""
    out = {k: read(step, f"{l}.{k}", k in GAINS, opt) for k in KINDS}
    if os.path.exists(os.path.join(step, f"{l}.g.npy")):
        out["g"] = read(step, f"{l}.g", False, opt)
    return out


# ------------------------------------------------------------------ the operations

def layer_plan(NL, NL2, where="interleave", plan=None):
    """The grown model's layers as a list of (source layer, new): new = True is a new layer initialized from that
    source layer. The source layers keep their order (each exactly once): the residual stream's order is the
    function. plan: "0,n,1,n,..." (an int: that source layer; "n": a new layer from the source layer before it, or
    after it at the start; "nK": a new layer from source layer K)."""
    if plan:
        out, last = [], None
        items = [s.strip() for s in plan.split(",") if s.strip()]
        for s in items:
            if s.startswith("n"):
                out.append((int(s[1:]) if len(s) > 1 else last, True))
            else:
                last = int(s)
                out.append((last, False))
        first = next((i for i, nw in out if not nw), 0)
        out = [(first if i is None else i, nw) for i, nw in out]
        old = [i for i, nw in out if not nw]
        if old != list(range(NL)):
            raise ValueError(f"plan: the source layers 0..{NL - 1} each once, in order (got {old})")
        if any(not 0 <= i < NL for i, _ in out):
            raise ValueError("plan: a new layer's source out of range")
        if NL2 is not None and len(out) != NL2:
            raise ValueError(f"plan: {len(out)} layers, --layers {NL2}")
        return out
    k = NL2 - NL
    if k < 0:
        raise ValueError("layers: the grown model has at least the source's layers")
    if where == "append":
        return [(i, False) for i in range(NL)] + [(NL - 1, True)] * k
    if where == "prepend":
        return [(0, True)] * k + [(i, False) for i in range(NL)]
    if where != "interleave":
        raise ValueError("where: interleave, append or prepend")
    out = []
    for i in range(NL):             # new layers spread evenly, each after the source layer it copies
        out.append((i, False))
        out += [(i, True)] * ((i + 1) * k // NL - i * k // NL)
    return out


def layer_sources(pl):
    """The source layer of each grown layer (a kept layer's own index, a new layer's copied one): the map a per-layer
    setting goes through (the attention windows: grown_window, which maps window.npy's layers the same way: a kept
    layer keeps its window, a new layer takes its source layer's)."""
    return [src for src, _ in pl]


def _cube_cols(F, F2):
    """Column i F2 + j of the widened cube for old column i F + j."""
    i, j = np.divmod(np.arange(F * F), F)
    return i * F2 + j


def _xy_rows(F, F2):
    """Rows of the widened W_xy (2 F2) for the old rows (2 F): x half at 0..F-1, y half at F2..F2+F-1."""
    r = np.arange(2 * F)
    return np.where(r < F, r, r - F + F2)


def _mean_r2(r2):
    return sum(r2) // len(r2) if r2 else 0


def widen(L, F, F2, rng):
    """Layer L (dict kind -> Ten) with F2 >= F code units per half, exactly (module docstring)."""
    if F2 == F:
        return L
    out = dict(L)
    xy, C = L["xy"], L["C"]
    D = C.P.shape[0]
    rows = _xy_rows(F, F2)
    P = np.zeros((2 * F2, xy.P.shape[1]), np.int16)
    P[rows] = xy.P
    e = np.zeros(2 * F2, I64)
    e[rows] = xy.e
    for h in range(2):                      # new rows: zero, with the median scale of their half
        e[h * F2 + F:(h + 1) * F2] = int(np.median(xy.e[h * F:(h + 1) * F]))
    m = r2 = None
    if xy.r2 is not None:
        m = np.zeros(P.shape, np.int16)
        m[rows] = xy.m
        r2 = [0] * (2 * F2)
        for r, s in zip(rows, xy.r2):
            r2[r] = s
        for h in range(2):
            mu = _mean_r2(xy.r2[h * F:(h + 1) * F])
            for r in range(h * F2 + F, (h + 1) * F2):
                r2[r] = mu
    out["xy"] = Ten(P, e, m, r2, xy.c, xy.t)
    cols = _cube_cols(F, F2)
    new = np.setdiff1d(np.arange(F2 * F2), cols)
    PC = np.zeros((D, F2 * F2), np.int16)
    PC[:, cols] = C.P
    PC[:, new] = np.take_along_axis(C.P, rng.integers(0, F * F, (D, len(new))), axis=1)   # the row's own entries
    mC = None
    if C.r2 is not None:
        mC = np.zeros(PC.shape, np.int16)
        mC[:, cols] = C.m
    out["C"] = Ten(PC, C.e, mC, C.r2, C.c, C.t)
    return out


def _shuffle_rows(P, rng):
    return np.take_along_axis(P, rng.permuted(np.tile(np.arange(P.shape[1]), (P.shape[0], 1)), axis=1), axis=1)


def new_layer(src, F, F2, init, rng):
    """A new layer from source layer src (its original width F): gains, W_qkv, W_xy copied (init "copy") or each row
    shuffled (init "shuffle"; the same row maxima, so the same scales), new code units' W_xy rows from random rows of
    their half (shuffled), W_o and C zero (row scales from src); a fresh optimizer state."""
    if init not in ("copy", "shuffle"):
        raise ValueError("init: copy or shuffle")
    out = {g: Ten(src[g].P.copy()).fresh() for g in GAINS}
    q = src["qkv"].P if init == "copy" else _shuffle_rows(src["qkv"].P, rng)
    out["qkv"] = Ten(q.copy(), src["qkv"].e.copy()).fresh()
    xy = src["xy"]
    P = np.zeros((2 * F2, xy.P.shape[1]), np.int16)
    e = np.zeros(2 * F2, I64)
    for h in range(2):
        pick = np.concatenate([np.arange(F), rng.integers(0, F, F2 - F)]) + h * F
        Ph = xy.P[pick]
        if init == "shuffle":
            Ph = _shuffle_rows(Ph, rng)
        Ph[F:] = _shuffle_rows(Ph[F:], rng)            # new units: not a duplicate of the row they come from
        P[h * F2:(h + 1) * F2], e[h * F2:(h + 1) * F2] = Ph, xy.e[pick]
    out["xy"] = Ten(P, e).fresh()
    out["o"] = Ten(np.zeros_like(src["o"].P), src["o"].e.copy()).fresh()
    D = src["C"].P.shape[0]
    out["C"] = Ten(np.zeros((D, F2 * F2), np.int16), src["C"].e.copy()).fresh()
    if "g" in src:                          # (the output gate: zero, m = 1; its O is zero anyway: W_o is)
        out["g"] = Ten(np.zeros_like(src["g"].P), src["g"].e.copy()).fresh()
    return out


# ------------------------------------------------------------------ residual width (d_model) with more heads

def regrid(x, rows, nrows, ncols, newcols, newrows, rng):
    """Matrix x (R, C) into (nrows, ncols): old row i at rows[i], old columns in place (0..C-1). The old rows' new
    columns: "sample" (entries drawn from the row's own, so its max and scale stay) or "zero". newrows: [(indices,
    group, mode)]: mode "zero" (scale: the median of the group's rows) or "copy" (a random row of the group, its entries
    shuffled over the full width, with its scale). Momentum: the old entries in place, 0 elsewhere; r2: the old rows',
    the new rows the mean of their group's."""
    R, C = x.P.shape
    P = np.zeros((nrows, ncols), np.int16)
    e = np.zeros(nrows, I64)
    P[rows, :C], e[rows] = x.P, x.e
    if ncols > C and newcols == "sample":
        P[rows, C:] = np.take_along_axis(x.P, rng.integers(0, C, (R, ncols - C)), axis=1)
    for idx, grp, mode in newrows:
        if mode == "zero":
            e[idx] = int(np.median(x.e[grp]))
        else:
            src = rng.choice(grp, len(idx))
            full = np.concatenate([x.P[src], np.take_along_axis(x.P[src], rng.integers(0, C, (len(idx), ncols - C)),
                                                                axis=1)], axis=1)
            P[idx], e[idx] = _shuffle_rows(full, rng), x.e[src]
    m = r2 = None
    if x.r2 is not None:
        m = np.zeros(P.shape, np.int16)
        m[rows, :C] = x.m
        r2 = [0] * nrows
        for i, r in enumerate(rows):
            r2[r] = x.r2[i]
        for idx, grp, _ in newrows:
            mu = _mean_r2([x.r2[g] for g in grp])
            for i in idx:
                r2[i] = mu
    return Ten(P, e, m, r2, x.c, x.t)


def widen_gain(x, D2):
    """A gain vector padded to D2 with the mean of its entries (they multiply zeros); momentum padded with 0."""
    D = x.P.shape[0]
    P = np.concatenate([x.P, np.full(D2 - D, int(np.mean(x.P)), I64)])
    m = None if x.m is None else np.concatenate([x.m, np.zeros((1, D2 - D), np.int16)], axis=1)
    return Ten(P, None, m, x.r2, x.c, x.t)


def widen_d(L, D, D2, rng):
    """Layer L at residual width D2 >= D (the head size fixed, so D2 - D new heads), exactly with the base width D0
    (cfg): the residual stream's new dims are 0 and stay 0 (every row writing them zero: W_o's and C's new rows), the
    new heads' W_v rows zero (v^ = 0, so their attention output is 0 and o8's absmax unchanged), their W_q / W_k rows
    copies of random old rows of the same block (shuffled); every old row's new columns (reading the zero dims, or W_o's
    reading the new heads' zero output) sampled from the row, so the new parts get gradients."""
    if D2 == D:
        return L
    out = {g: widen_gain(L[g], D2) for g in GAINS}
    old, new = np.arange(D), np.arange(D, D2)
    q = L["qkv"]
    rows = np.concatenate([old + b * D2 for b in range(3)])
    out["qkv"] = regrid(q, rows, 3 * D2, D2, "sample",
                        [(new + b * D2, old + b * D, "zero" if b == 2 else "copy") for b in range(3)], rng)
    out["o"] = regrid(L["o"], old, D2, D2, "sample", [(new, old, "zero")], rng)
    xy = L["xy"]
    out["xy"] = regrid(xy, np.arange(xy.P.shape[0]), xy.P.shape[0], D2, "sample", [], rng)
    C = L["C"]
    out["C"] = regrid(C, old, D2, C.P.shape[1], "zero", [(new, old, "zero")], rng)
    if "g" in L:                            # the output gate (H x D): the new heads' rows zero (m = 1, their O is 0),
        g = L["g"]                          # the old rows' new columns sampled (they read h's zero dims)
        H, DH = g.P.shape[0], D // g.P.shape[0]
        out["g"] = regrid(g, np.arange(H), D2 // DH, D2, "sample", [(np.arange(H, D2 // DH), np.arange(H), "zero")],
                          rng)
    return out


def grown_window(src_vec, nl, nh, pl, H2, new_window="copy"):
    """The grown model's window vector (H.window_layout's [S, W(l, h)...]) for the plan pl from the source's (None: all
    global): source layers keep theirs, new layers copy their source layer's (new_window = W: W for every head of
    them), new heads (H2 > nh) the layer's largest window. None when no head of the grown model is local."""
    win = H.window_split(src_vec, nl, nh)
    W, S = (win[0], win[1]) if win is not None else (np.zeros((nl, nh), I64), H.SINKS)
    W2 = np.zeros((len(pl), H2), I64)
    for l2, (l, new) in enumerate(pl):
        row = W[l]
        if new and new_window != "copy":
            row = np.full(nh, int(new_window), I64)
        W2[l2, :nh] = row
        W2[l2, nh:] = row.max()
    return H.window_layout(len(pl), H2, heads=W2, sinks=S) if W2.any() else None


def grow(src, out, layers=None, where="interleave", plan=None, init="copy", ffn=None, opt="keep", seed=0,
         force=False, log=print, dmodel=None, heads=None, new_window="copy"):
    """Write the grown checkpoint OUT (a RUN/step_NNNNN dir; RUN/cfg.npy gets the grown shape) from SRC. One layer in
    memory at a time. dmodel: the residual width D2 (the head size kept: heads = D2 / DH; the cfg's base width D0
    stays the source's). Returns the grown Cfg."""
    if opt not in ("keep", "reset"):
        raise ValueError("opt: keep or reset")
    cfg = load_cfg(src)
    F, F2 = cfg.F, ffn or cfg.F
    if F2 < F:
        raise ValueError("ffn: at least the source's F")
    D, D2 = cfg.D, dmodel or cfg.D
    if D2 < D or D2 % cfg.DH:
        raise ValueError(f"dmodel: at least {D} and a multiple of the head size {cfg.DH}")
    H2 = D2 // cfg.DH
    if heads is not None and heads != H2:
        raise ValueError(f"heads: the head size {cfg.DH} is kept, so d{D2} has {H2} heads")
    pl = layer_plan(cfg.NL, layers if plan else (layers or cfg.NL), where, plan)
    cfg2 = H.Cfg(cfg.V, D2, len(pl), H2, F2, cfg.KVQ, cfg.B, cfg.T, cfg.CQ, cfg.DI, cfg.D0, cfg.NG)   # (the bounds)
    run = os.path.dirname(os.path.abspath(out))
    if os.path.exists(out) and os.listdir(out) and not force:
        raise FileExistsError(f"{out} exists (--force replaces it)")
    if os.path.abspath(src) == os.path.abspath(out):
        raise ValueError("OUT is SRC")
    rc = os.path.join(run, "cfg.npy")
    v2 = grown_cfg_vec(src, cfg2)
    if os.path.exists(rc) and not np.array_equal(np.load(rc), v2) and not force:
        raise FileExistsError(f"{rc} holds another shape {np.load(rc).tolist()} (a new run dir, or --force)")
    os.makedirs(out, exist_ok=True)
    np.save(rc, v2)
    for f in RUN_FILES:             # (the step dir's own first, as run_file: e.g. scripts/trit_e_ckpt.py's links)
        p = run_file(src, f)
        if p is not None and (force or not os.path.exists(os.path.join(run, f))):
            shutil.copyfile(p, os.path.join(run, f))
    from tern import intref_hybrid_decode as HD
    wv = grown_window(HD.window_of(src), cfg.NL, cfg.H, pl, H2, new_window)
    rw = os.path.join(run, "window.npy")
    if wv is not None:
        np.save(rw, wv)
    elif os.path.exists(rw):
        os.remove(rw)
    for f in CARRY:
        if os.path.exists(os.path.join(src, f)):
            shutil.copyfile(os.path.join(src, f), os.path.join(out, f))
    o = has_opt(src)
    put = (lambda n, x: write(out, n, x.fresh())) if (o and opt == "reset") else (lambda n, x: write(out, n, x))
    rng = np.random.default_rng(seed)
    E = read(src, "E", False, o)
    put("E", regrid(E, np.arange(cfg.V), cfg.V, D2, "zero", [], rng))        # new dims of x0: 0 (a trit E stays one)
    et = o and opt == "keep" and has_etrit(src)
    if et:                          # a trit E's update state, widened as E (opt reset / none: the trainer's fresh one)
        acc, tst, r2 = read_etrit(src)
        write_etrit(out, widen_etrit(acc, D2), tst, r2)
        if os.path.exists(os.path.join(src, "E.tset.txt")):     # (its settings: egamma= ..., the trainer's)
            shutil.copyfile(os.path.join(src, "E.tset.txt"), os.path.join(out, "E.tset.txt"))
    # (hook: input-side group rows (gin=1, not in the model yet) are read by token like E's rows and write the
    # residual: they grow as E and grp do, new columns zero; docs/grow.md "Hooks")
    put("gf", widen_gain(read(src, "gf", True, o), D2))
    if cfg.NG:                      # the two-level head: the group scorer as E (new columns 0), the map copied
        put("grp", regrid(read(src, "grp", False, o), np.arange(cfg.NG), cfg.NG, D2, "zero", [], rng))
        shutil.copyfile(groups_path(src), os.path.join(out, "groups.npy"))
        if not os.path.exists(os.path.join(run, "groups.npy")):
            shutil.copyfile(groups_path(src), os.path.join(run, "groups.npy"))
    if cfg.DI:
        pj = read(src, "proj", False, o)
        put("proj", regrid(pj, np.arange(D), D2, cfg.DI, "zero", [(np.arange(D, D2), np.arange(D), "zero")], rng))
    cache = {}
    for l2, (l, new) in enumerate(pl):
        if l not in cache:
            cache = {l: widen_d(read_layer(src, l, o), D, D2, rng)}
        L = new_layer(cache[l], F, F2, init, rng) if new else widen(cache[l], F, F2, rng)
        for k in L:
            x = L[k]
            if not o:
                x = Ten(x.P, x.e)
            put(f"{l2}.{k}", x)
    feats = [f for f, on in (("trit E state", et), ("qlevels", run_file(src, "qlevels.npy")),
                             ("YaRN", run_file(src, "rope.npy")), ("two-level head", cfg.NG)) if on]
    log(f"grew {src} (d{D} H{cfg.H} L{cfg.NL} F{F}) -> {out} (d{D2} H{H2} L{cfg2.NL} F{F2}, base width {cfg2.D0}): "
        + "layers "
        + " ".join(f"{l}+" if nw else str(l) for l, nw in pl)
        + f"; optimizer state: {'none in the source' if not o else opt}"
        + (f"; carried: {', '.join(feats)}" if feats else "")
        + ("" if wv is None else f"; local heads {int((wv[1:] > 0).sum())} of {len(wv) - 1} (window.npy)"))
    return cfg2


# ------------------------------------------------------------------ the check: the reference forward from the files

class StepModel(H.Trainer):
    """tern/intref_hybrid.py Trainer.forward on a checkpoint dir, each tensor read from its file when the forward
    needs it (one layer's integers in memory at a time; no rule state)."""

    def __init__(self, step, B, T):
        self.cfg = load_cfg(step, B, T)
        self.dir = step
        from tern import intref_hybrid_decode as HD
        self.cfg.yarn = HD.rope_of(step)                    # a YaRN fine-tune's tables (rope.npy)
        self.win = H.window_split(HD.window_of(step), self.cfg.NL, self.cfg.H)   # local / global attention
        self.table, self.tableq = H.ckpt_tables(self.cfg, T)
        L, t0 = H.yarn_at(self.cfg.yarn, T)                 # the global heads' RoPE (rope_glob.npy; Trainer.ltab)
        self.gtab = H.glob_tables(T, self.cfg.DH, t0, L, HD.ropeint_of(step), HD.rope_glob_of(step))
        self.qlevels = HD.qlevels_of(step)                  # quantized queries (qlevels.npy)
        self.gate = getattr(self.cfg, "GATE", 0)            # per-head output gates (cfg GATE: L.g)
        self.freeze = False
        self.thr = None             # dense cube (Trainer.forward reads the sparse pairs' thresholds)
        self.groups = load_groups(step) if self.cfg.NG else None

    def _ld(self, n):
        return np.load(os.path.join(self.dir, n + ".npy")).astype(I64)

    def W8(self, n):
        return H.w8(self._ld(n))

    def e(self, n):
        return self._ld(n + ".e")

    def g(self, n):
        return self._ld(n)


def logits(step, tok):
    """The training forward's logits (B T, V) Q16 of windows tok (B, T)."""
    return scores(step, tok)[0]


def scores(step, tok):
    """The training forward's logits (B T, V) Q16 of windows tok (B, T) and (a two-level head) its group scores (B T,
    NG), else None."""
    tok = np.asarray(tok, I64)
    B, T = tok.shape
    m = StepModel(step, B, T)
    f = m.forward(tok.reshape(-1), np.zeros(B * T, I64))
    return f["logits"], f.get("gl")


# ------------------------------------------------------------------ the spec's trainer <-> checkpoint files

def save_trainer(tr, step):
    """A tern/intref_hybrid.py Trainer's parameters and rule states as a checkpoint dir (RUN/cfg.npy too)."""
    os.makedirs(step, exist_ok=True)
    np.save(os.path.join(os.path.dirname(os.path.abspath(step)), "cfg.npy"), tr.cfg.vec())
    for n, st in tr.st.items():
        gain = st.kind != "embed"
        write(step, n, Ten(st.P.reshape(-1) if gain else st.P, None if gain else st.e, st.m, list(st.norm.r2),
                           st.norm.c, st.t))
    if getattr(tr, "groups", None) is not None:      # (a two-level head's map, as the trainer's checkpoints)
        np.save(os.path.join(step, "groups.npy"), np.asarray(tr.groups, I64))
    if tr.tst is not None:                           # a trit E's update state (save_etrit)
        ts = tr.tst
        write_etrit(step, ts.acc.astype(np.int8), [ts.t, ts.flips, ts.rms_q, ts.K, ts.S, ts.c, ts.frac], ts.r2)
    run = os.path.dirname(os.path.abspath(step))     # the run files (the trainer writes them in RUN)
    if getattr(tr, "qlevels", 0):
        np.save(os.path.join(run, "qlevels.npy"), np.array([tr.qlevels], I64))
    if tr.yarn > 0:
        np.save(os.path.join(run, "rope.npy"), np.array([tr.yarn_t0, tr.yarn], I64))
    if tuple(getattr(tr, "rope_glob", H.ROPE_GLOB_DEFAULT)) != H.ROPE_GLOB_DEFAULT:
        np.save(os.path.join(run, "rope_glob.npy"), np.array(tr.rope_glob, I64))


def load_trainer(step, B=None, T=None, opt=True, **kw):
    """A Trainer on a checkpoint dir (kw: Trainer's seed, steps, warmup, lr, ...), with its rule states (opt and the
    files present: momentum, r2, c, t) or a fresh optimizer, as the trainer's from=STEP from_opt=1 / from=STEP. The
    run's features come from its files unless kw gives them: qlevels (qlevels.npy), YaRN (rope.npy) and a trit E (E's
    update state E.tacc ...: etrit=1, its frac; with opt the state itself, else a fresh update)."""
    from tern import intref_hybrid_decode as HD
    cfg = load_cfg(step, B, T)
    par = {}
    for n, _, _ in H.mat_names(cfg):
        par[n] = np.load(os.path.join(step, n + ".npy")).astype(I64)
        par[n + ".e"] = np.load(os.path.join(step, n + ".e.npy")).astype(I64)
    for n in H.gain_names(cfg):
        par[n] = np.load(os.path.join(step, n + ".npy")).astype(I64)
    if cfg.NG and "groups" not in kw:
        kw = dict(kw, groups=load_groups(step))
    L, t0 = HD.rope_of(step)
    kw = {"qlevels": HD.qlevels_of(step), "yarn": L, "yarn_t0": t0, "window": HD.window_of(step),
          "rope_glob": HD.rope_glob_of(step), **kw}
    et = read_etrit(step) if has_etrit(step) else None
    if et is not None:
        kw = {"etrit": 1, "efrac": et[1][6], **kw}
    tr = H.Trainer(cfg, par, **kw)
    if opt and has_opt(step):
        for n, st in tr.st.items():
            x = read(step, n, st.kind != "embed")
            st.m = np.asarray(x.m, np.int16).reshape(st.P.shape)
            st.norm.r2, st.norm.c, st.t = list(x.r2), x.c, x.t
    if opt and et is not None and tr.tst is not None:
        acc, v, r2 = et
        ts = tr.tst
        assert acc.shape == ts.acc.shape and v[6] == ts.frac, "etrit: the update state's shape / frac"
        ts.acc[:] = acc
        ts.t, ts.flips, ts.rms_q, ts.K, ts.S, ts.c = v[:6]
        ts.r2 = r2
    return tr
