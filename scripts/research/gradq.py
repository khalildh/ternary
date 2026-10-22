"""Compressed gradient exchange for data-parallel training of the integer hybrid (tern/intref_hybrid.py).

Question: can W data-parallel workers exchange a *quantized* partial gradient instead of the exact int64
one, and how far can the compression go before training degrades?  The thing that matters is not the loss
alone but the *discrete* decisions the trit update makes: E's trit update (tern/intref_update.py
apply_update, docs/integer_update.md) integrates sub-threshold gradients in an int8 accumulator until it
crosses level 2 and flips a trit.  Quantization noise can be harmless while it is averaged into an
accumulator and harmful once it decides flips, so every arm reports flips as well as loss.

Arms (per-row rounding, what a worker would put on the wire).  The compression column is against the
int32 a worker actually sends: the spec requires the gradient to fit int32 (apply_update raises
"gradient must fit int32"; docs/data_parallel.md's per-worker buffers are int32), so the 8x / 16x / 32x
one gets by comparing with the reduced int64 G overstates the saving by two.

    exact   int64                      1x
    int8    127 levels per row         4x
    int4      7 levels per row         8x
    trit      1 level  per row        16x   (scale = max |row|)
    trit-am   absmean trits           16x   (--arms; the repo's own ternary rule on the gradient row)

Modes:

    diag    flips vs steps: how long until the trit update actually flips anything
    comp    the compression sweep at W = 1 (the aggregated gradient quantized once)
    dp      W = 1, 2, 4, 8 workers: each shard's gradient quantized on its own, then summed
    tensor  per-tensor: quantize only E, or only the body, or only the gains
    flipset counterfactual: along one exact trajectory, which trits each arm would have flipped

Usage:  python -m scripts.research.gradq MODE [steps] [--seeds N] [--d 128] ...
Pure numpy, CPU only.

## Results (October 2026)

**Flips need etrit=1, and then they are plentiful at the default hyper-parameters.** The trit update runs
only on E and only under `Trainer(etrit=1)`; with the default `etrit=0` E is trained by the srm rule like
every other tensor, so no accumulator and no flip exists in the run, and `Trainer.update`'s info dict has
no "flips" key to read either. With etrit=1 and the stock eeta=1311 / egamma=33: d128 L4 V8192 B8 T64
flips first at step 2 and 6972 times over 120 steps (peak ~120/step near step 10, settling to 5-10);
d128 L4 V4096 B8 T48 flips first at step 4 and ~1175 times over 40 steps. etrit=0 at the same config:
0 at every step. No raised eta is needed (`--fast` has it flipping thousands per step, for stress only).

**Loss and flips, 40 steps, 2 seeds, d128 L4 V4096 B8 T48, each worker quantizing its own shard**
(loss delta against the exact reduction at the same W; E flips over the run, exact ~1170-1180):

    arm        W=1 loss    flips | W=2 loss   flips | W=4 loss   flips | W=8 loss   flips
    int8        +0.0051     1158 | +0.0069    1171  | -0.0032    1174  | +0.0008    1184
    int4        -0.0004     1170 | +0.0004    1176  | -0.0140    1184  | -0.0002    1178
    trit        +0.2661      677 | +0.2472     668  | +0.2361     686  | +0.2549     678
    trit-am     +0.0840     1124 | +0.0783    1178  | +0.0742    1208  | +0.0732    1219

**Averaging over workers does not rescue trits.** The hypothesis that W independent quantizers cancel
enough error to make ternary exchange safe is not supported: the trit penalty is 0.25 +- 0.02 nats at
every worker count from 1 to 8, and max-scaled trits lose 42% of the run's flips at W = 8 just as at
W = 1. The improvement with W is real but tiny (see the flip agreement below, +5 points from W=1 to W=8).

**Which trits flip** (counterfactual along one exact trajectory, so the update's PRNG draw is identical
in every arm and only G differs; 40 steps, 2 seeds, ~2345 exact flips):

    arm        W=1 agree   W=2     W=8 | body int8 moves, W=8
    int8          99.7%   99.7%   99.7% |  99.8%
    int4          94.9%   96.0%   96.6% |  97.4%
    trit          57.6%   59.2%   62.6% |  82.4%
    trit-am       77.2%   78.3%   80.4% |  91.3%

**E is the tensor that cannot take it** (W = 1, 40 steps, 2 seeds). Quantizing only the body is nearly
free even at trits; quantizing only E costs the whole penalty:

    int4: all -0.0004   E only +0.0017   body only -0.0038
    trit: all +0.2661   E only +0.2777   body only +0.0166

and quantizing E alone reproduces the whole flip disagreement (trit E-only: 57.8% at W=1, 62.7% at W=8,
against 57.6% / 62.6% when everything is quantized) while leaving the body's int8 moves 98-100% intact.
So the damage is E's own gradient deciding different flips, not an indirect effect through the clip
factor. This is the awkward way round: E is also the majority of the traffic.

**Recommendation: int8 per row, and no further for E.** int8 is free on both measures (loss within
+-0.007, 99.7% of flips identical, 99.8% of the body's int8 moves identical) at every worker count.
int4 is defensible for the body and marginal for E: the loss is indistinguishable but 3-5% of flips
already differ, which at longer horizons is untested here. Ternary exchange of E's gradient is not
usable as it stands at any worker count: max-scaled trits cost 0.25 nats, and even the absmean rule --
which fixes the flip *count* -- still puts a fifth of the flips on the wrong weights for 0.07-0.08 nats.
"""
import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tern import intref_hybrid as IH  # noqa: E402

I64 = np.int64

# "trits move within 3 steps" (tests/test_hybrid_trit_e.py OPTS); the defaults are ETRIT_ETA = 1311,
# ETRIT_GAMMA = 33, escale = 0, which need O(100) consistent steps to push an accumulator over level 2.
FAST_ETRIT = dict(eeta=20000, egamma=2000, escale=1 << 14)


# ---------------------------------------------------------------- the quantizer (the wire format)

def absmean_trits(a):
    """The repo's own ternary rule (ternarize_rows_unchecked) applied to a gradient row: keep the sign where
    |g| > 0.7 mean |g|, and scale by the mean of the kept magnitudes.  Max-scaled trits (levels = 1) zero
    everything below half the row's largest entry, which throws away nearly all of a heavy-tailed gradient;
    this is the ternary quantizer the repo would actually use."""
    n = a.shape[1]
    S = np.abs(a).sum(axis=1, keepdims=True)
    keep = 10 * n * np.abs(a) > 7 * S
    cnt = keep.sum(axis=1, keepdims=True)
    A = (np.abs(a) * keep).sum(axis=1, keepdims=True)
    s = np.where(cnt > 0, (A + cnt // 2) // np.maximum(cnt, 1), 0)
    return np.sign(a) * keep * s


def quantize(G, levels, keys=None):
    """Per-row symmetric rounding to `levels` steps either side of zero: scale = max|row| // levels,
    value = round(g / scale) * scale.  levels = 0: exact (identity); levels = -1: absmean trits.
    keys: only these tensors."""
    if not levels:
        return G
    out = {}
    for k, g in G.items():
        a = np.asarray(g)
        if a.ndim != 2 or (keys is not None and k not in keys):
            out[k] = g
            continue
        if levels < 0:
            out[k] = absmean_trits(a)
            continue
        m = np.abs(a).max(axis=1, keepdims=True)
        s = np.maximum(m // levels, 1)
        out[k] = (np.round(a / s).astype(I64)) * s
    return out


ALL_ARMS = [(0, "exact int64", "1x"), (127, "int8", "8x"), (7, "int4", "16x"), (1, "trit", "32x")]
# opt-in only (--arms), so the default sweep is unchanged
EXTRA_ARMS = [(-1, "trit-am", "32x")]
ARMS = list(ALL_ARMS)


# ---------------------------------------------------------------- model / data

def make_cfg(a):
    return IH.Cfg(a.V, a.d, a.layers, a.heads, a.ffn, 4, a.B, a.T)


def init_par(cfg, seed, etrit):
    """The same random initialization the earlier probe used, optionally with E ternarized (etrit=1)."""
    rng = np.random.default_rng(seed)
    V, D, NL, F = cfg.V, cfg.D, cfg.NL, cfg.F
    parts = [rng.normal(0, 0.05, V * D)]
    for _ in range(NL):
        parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.05, 3 * D * D), rng.normal(0, 0.02, D * D),
                  1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D),
                  rng.normal(0, 0.02, F * F * D)]
    parts.append(1 + rng.normal(0, 0.1, D))
    par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
    if etrit:
        par["E"], par["E.e"] = IH.ternarize_rows(par["E"], par["E.e"])
    return par


_TOK = {}


def tokens(cfg, steps, seed):
    """Real TinyStories windows from data/train.bin, a different slice per seed."""
    need = cfg.N * (steps + 2)
    off = seed * need
    key = (need, off)
    if key not in _TOK:
        raw = np.fromfile("data/train.bin", dtype=np.uint16, count=need, offset=2 * off)
        _TOK[key] = np.minimum(raw.astype(I64), cfg.V - 1)
    return _TOK[key]


def windows(tok, cfg, s):
    """Step s's (B, T) inputs and targets: B consecutive windows of T, targets shifted by one (evaluate's
    windows; the forward takes them flattened)."""
    w = np.stack([tok[s * cfg.N + i * cfg.T: s * cfg.N + (i + 1) * cfg.T + 1] for i in range(cfg.B)])
    return w[:, :-1], w[:, 1:]


# ---------------------------------------------------------------- running a run

def etrits(tr):
    """E's trits (the int16 master is t << 8 under etrit=1)."""
    return (tr.st["E"].P >> 8).astype(np.int8)


def body8(tr, cfg):
    """The int8 copies of the body matrices, concatenated: the other discrete state a step can move."""
    return np.concatenate([IH.w8(tr.st[n].P).reshape(-1) for n, _, _ in IH.mat_names(cfg) if n != "E"])


class Run:
    """One training run: a Trainer plus the gradient path (worker count, quantization level)."""

    def __init__(self, a, seed, levels, nw=1, keys=None, etrit=True):
        self.a, self.cfg, self.levels, self.nw, self.keys = a, make_cfg(a), levels, nw, keys
        assert a.B % nw == 0, "workers must divide the batch"
        self.scfg = IH.Cfg(a.V, a.d, a.layers, a.heads, a.ffn, 4, a.B // nw, a.T)
        self.tr = IH.Trainer(self.cfg, init_par(self.cfg, seed, etrit), seed=seed, steps=a.steps,
                             warmup=a.warmup, etrit=int(etrit), **(FAST_ETRIT if a.fast else {}))
        self.etrit = etrit
        self.e0 = etrits(self.tr) if etrit else None
        self.b0 = body8(self.tr, self.cfg)
        self.losses, self.flips, self.bflips = [], [], []

    def grad(self, tok, tgt):
        """The step's gradient: nw shards, each quantized on its own, summed (the exact reduction when
        levels = 0).  nw = 1 is the whole aggregated gradient quantized once."""
        tr, n = self.tr, self.nw
        if n == 1:
            tk, tg = tok.reshape(-1), tgt.reshape(-1)
            f = tr.forward(tk, tg)
            G = tr.backward(f, tk, tr.t)
            return quantize(G, self.levels, self.keys), int(f["loss"].sum()), int((tg >= 0).sum())
        tot, cnt, out = 0, 0, None
        cfg0, tr.cfg = tr.cfg, self.scfg
        try:
            b = self.a.B // n
            for w in range(n):
                tk = tok[w * b:(w + 1) * b].reshape(-1)
                tg = tgt[w * b:(w + 1) * b].reshape(-1)
                f = tr.forward(tk, tg)
                Gw = quantize(tr.backward(f, tk, tr.t), self.levels, self.keys)
                tot += int(f["loss"].sum())
                cnt += int((tg >= 0).sum())
                out = Gw if out is None else {k: out[k] + Gw[k] for k in out}
        finally:
            tr.cfg = cfg0
        return out, tot, cnt

    def step(self, tok, tgt):
        tr = self.tr
        tr.t += 1
        e_before = etrits(tr) if self.etrit else None
        b_before = body8(tr, self.cfg)
        G, loss, n = self.grad(tok, tgt)
        tr.update(G, tr.t)
        self.losses.append(loss / max(n, 1) / 65536.0)
        self.flips.append(int((etrits(tr) != e_before).sum()) if self.etrit else 0)
        self.bflips.append(int((body8(tr, self.cfg) != b_before).sum()))

    def run(self, tok):
        for s in range(self.a.steps):
            self.step(*windows(tok, self.cfg, s))
        return self

    def summary(self):
        tail = max(1, self.a.steps // 10)
        return dict(loss=float(np.mean(self.losses[-tail:])), flips=int(sum(self.flips)),
                    bflips=int(sum(self.bflips)),
                    ediff=int((etrits(self.tr) != self.e0).sum()) if self.etrit else 0,
                    bdiff=int((body8(self.tr, self.cfg) != self.b0).sum()))


# ---------------------------------------------------------------- modes

def counterfactual(tr, G, t, cfg):
    """The discrete decisions one update from gradient dict G would make, leaving the trainer untouched:
    (E's flipped trits, the body's moved int8 weights), both as flat bool arrays.  Comparing arms along one
    trajectory keeps run-to-run drift out of the comparison; the update's PRNG is a function of (seed, t),
    so the stochastic rounding is the same draw in every arm and only G differs."""
    snap = copy.deepcopy((tr.st, tr.tst))
    e_before = etrits(tr)
    b_before = body8(tr, cfg)
    tr.update(G, t)
    moved = (etrits(tr) != e_before), (body8(tr, cfg) != b_before)
    tr.st, tr.tst = snap
    return moved


def mode_flipset(a):
    """Along one exact trajectory, per step: the flips the exact gradient makes, and the flips each
    quantized arm *would* have made from the same state, for each worker count.  Reports, summed over the
    run, |exact|, |arm|, |exact & arm| (same trit, same step), |arm \\ exact| and |exact \\ arm|."""
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    acc = {}  # (nw, name) -> [n_exact, n_arm, n_both, n_extra, n_miss]
    for sd in seeds:
        r = Run(a, sd, 0, nw=1)
        tr, cfg = r.tr, r.cfg
        tok = tokens(cfg, a.steps, sd)
        scfg = {nw: IH.Cfg(a.V, a.d, a.layers, a.heads, a.ffn, 4, a.B // nw, a.T) for nw in a.workers}
        for s in range(a.steps):
            tk, tg = windows(tok, cfg, s)
            tr.t += 1
            shards = {}
            for nw in a.workers:                       # each worker count's shard gradients, exact
                cfg0, tr.cfg = tr.cfg, scfg[nw]
                b = a.B // nw
                try:
                    shards[nw] = [tr.backward(tr.forward(tk[w * b:(w + 1) * b].reshape(-1),
                                                         tg[w * b:(w + 1) * b].reshape(-1)),
                                              tk[w * b:(w + 1) * b].reshape(-1), tr.t) for w in range(nw)]
                finally:
                    tr.cfg = cfg0
            for nw in a.workers:
                ex = {k: sum(g[k] for g in shards[nw]) for k in shards[nw][0]}
                me, mbe = counterfactual(tr, ex, tr.t, cfg)
                for lv, name, _ in [x for x in ARMS if x[0] != 0]:
                    q = {k: sum(quantize(g, lv, a.keys)[k] for g in shards[nw]) for k in shards[nw][0]}
                    mq, mbq = counterfactual(tr, q, tr.t, cfg)
                    v = acc.setdefault((nw, name), [0] * 8)
                    v[0] += int(me.sum()); v[1] += int(mq.sum())
                    v[2] += int((me & mq).sum()); v[3] += int((mq & ~me).sum()); v[4] += int((me & ~mq).sum())
                    v[5] += int(mbe.sum()); v[6] += int(mbq.sum()); v[7] += int((mbe & mbq).sum())
            # advance on the exact whole-batch gradient
            f = tr.forward(tk.reshape(-1), tg.reshape(-1))
            tr.update(tr.backward(f, tk.reshape(-1), tr.t), tr.t)
            r.losses.append(int(f["loss"].sum()) / max(int((tg >= 0).sum()), 1) / 65536.0)
        print(f"  [seed {sd} done, final loss {np.mean(r.losses[-max(1, a.steps // 10):]):.4f}]")
    print(f"\nCounterfactual flips along the exact trajectory, {a.steps} steps, {len(seeds)} seeds "
          f"(sums over steps and seeds)")
    print(f"  {'W':>2} {'arm':<6} | {'E: exact':>9} {'arm':>7} {'agree':>7} {'spurious':>9} {'missed':>7} "
          f"{'agree%':>7} | {'body: exact':>12} {'arm':>9} {'agree%':>7}")
    for (nw, name), v in sorted(acc.items()):
        print(f"  {nw:>2} {name:<6} | {v[0]:>9} {v[1]:>7} {v[2]:>7} {v[3]:>9} {v[4]:>7} "
              f"{(v[2] / v[0] if v[0] else 0):>6.1%} | {v[5]:>12} {v[6]:>9} "
              f"{(v[7] / v[5] if v[5] else 0):>6.1%}")


def mode_diag(a):
    """How many steps before the trit update flips anything, at the default and the fast hyper-parameters."""
    for fast in (False, True):
        a.fast = fast
        for etrit in (True, False):
            if not etrit and fast:
                continue
            t0 = time.time()
            r = Run(a, a.seed0, 0, etrit=etrit).run(tokens(make_cfg(a), a.steps, a.seed0))
            s = r.summary()
            cum, first = 0, None
            for i, f in enumerate(r.flips):
                cum += f
                if first is None and f:
                    first = i + 1
            print(f"  etrit={int(etrit)} {'fast' if fast else 'default'} eta: loss {s['loss']:.4f}  "
                  f"E flips {s['flips']} (first at step {first})  E trits changed {s['ediff']}  "
                  f"body int8 changes {s['bflips']} ({s['bdiff']} distinct)  [{time.time() - t0:.0f}s]")
            if r.flips:
                print(f"      flips per step: {r.flips[:10]} ... {r.flips[-10:]}")
            tst = r.tr.tst
            if tst is not None:
                acc = np.abs(tst.acc.astype(I64))
                print(f"      |acc| max {acc.max()} mean {acc.mean():.2f} of {4 << tst.frac} "
                      f"(threshold {2 << tst.frac}); K {tst.K} S {tst.S}")


def arm_table(a, rows, header):
    print(header)
    print(f"  {'arm':<14}{'cmp':>5}  " + "  ".join(f"{t:>22}" for t in ("loss (mean +- sd)", "E flips", "body int8 moves")))
    base = rows[0]
    for (name, comp, st) in rows:
        d = "" if st is base[2] else f"  ({np.mean(st['loss']) - np.mean(base[2]['loss']):+.4f})"
        print(f"  {name:<14}{comp:>5}  {np.mean(st['loss']):>10.4f} +- {np.std(st['loss']):<9.4f}"
              f"{d:<10}{np.mean(st['flips']):>10.0f} +- {np.std(st['flips']):<9.0f}"
              f"{np.mean(st['bflips']):>12.0f}")


def collect(a, levels, nw, keys, seeds):
    out = {k: [] for k in ("loss", "flips", "bflips", "ediff", "bdiff")}
    runs = []
    for sd in seeds:
        r = Run(a, sd, levels, nw=nw, keys=keys).run(tokens(make_cfg(a), a.steps, sd))
        for k, v in r.summary().items():
            out[k].append(v)
        runs.append(r)
    return out, runs


def mode_comp(a):
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    rows, ref = [], None
    for lv, name, comp in ARMS:
        t0 = time.time()
        st, runs = collect(a, lv, 1, None, seeds)
        if ref is None:
            ref = runs
            agree = ""
        else:
            agree = "  flip-set vs exact: " + ", ".join(
                f"{int((etrits(x.tr) != etrits(y.tr)).sum())}" for x, y in zip(runs, ref))
        rows.append((name, comp, st))
        print(f"  [{name} done {time.time() - t0:.0f}s]{agree}")
    arm_table(a, rows, f"\nW=1 (whole aggregated gradient quantized), {a.steps} steps, {len(seeds)} seeds")
    print("  flip-set line above: trits where the arm's final E differs from the exact arm's")


def mode_dp(a):
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    for nw in a.workers:
        rows = []
        for lv, name, comp in ARMS:
            t0 = time.time()
            st, _ = collect(a, lv, nw, None, seeds)
            rows.append((name, comp, st))
            print(f"  [W={nw} {name} {time.time() - t0:.0f}s]")
        arm_table(a, rows, f"\nW = {nw} workers, each quantizing its own shard, {a.steps} steps, "
                           f"{len(seeds)} seeds")


def mode_tensor(a):
    cfg = make_cfg(a)
    body = [n for n, _, _ in IH.mat_names(cfg) if n != "E"]
    seeds = list(range(a.seed0, a.seed0 + a.seeds))
    ex, _ = collect(a, 0, a.workers[0], None, seeds)
    for lv, name, comp in ARMS:
        if lv == 0:
            continue
        rows = [("exact int64", "1x", ex)]
        for tag, keys in (("all", None), ("E only", {"E"}), ("body only", set(body))):
            st, _ = collect(a, lv, a.workers[0], keys, seeds)
            rows.append((f"{name} {tag}", comp, st))
        arm_table(a, rows, f"\n{name} ({comp}) per tensor, W = {a.workers[0]}, {a.steps} steps, "
                           f"{len(seeds)} seeds")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["diag", "comp", "dp", "tensor", "flipset"])
    p.add_argument("steps", type=int, nargs="?", default=40)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--seed0", type=int, default=0)
    p.add_argument("--d", dest="d", type=int, default=128)
    p.add_argument("--layers", type=int, default=4)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--ffn", type=int, default=16)
    p.add_argument("--V", type=int, default=8192)
    p.add_argument("--B", type=int, default=8)
    p.add_argument("--T", type=int, default=64)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--arms", nargs="+", default=None, help="subset of exact/int8/int4/trit")
    p.add_argument("--only", dest="only", default="", help="flipset: quantize only these tensors (E, body)")
    p.add_argument("--fast", action="store_true", help="the fast trit hyper-parameters (flips within a few steps)")
    a = p.parse_args()
    cfg = make_cfg(a)
    global ARMS
    if a.arms:
        ARMS = [x for x in ALL_ARMS + EXTRA_ARMS if x[1].split()[0] in a.arms]
    a.keys = None
    if a.only == "E":
        a.keys = {"E"}
    elif a.only == "body":
        a.keys = {n for n, _, _ in IH.mat_names(cfg) if n != "E"}
    print(f"{a.mode}: {a.steps} steps, d{a.d} L{a.layers} V{a.V} B{a.B} T{a.T} ({cfg.N} tok/step), "
          f"{'fast' if a.fast else 'default'} etrit, seeds {a.seed0}..{a.seed0 + a.seeds - 1}")
    t0 = time.time()
    dict(diag=mode_diag, comp=mode_comp, dp=mode_dp, tensor=mode_tensor, flipset=mode_flipset)[a.mode](a)
    print(f"\n({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
