"""Local attention windows on a two-level-head hybrid (next6), no training: what W = 256 / 512 / 1024 costs in loss
(docs/next_pretraining.md "Local / global attention": "Window size on next6").

The checkpoint's own forward, integer for integer (tern/intref_hybrid.py Trainer.forward with window=, checked
against it below): its YaRN tables (rope.npy; yarn=L overrides), its quantized queries (qlevels.npy), the two-level
head's loss (intref_head2 group_logits + gathered_logits + loss2g, what the trainer reports), the image projector's
zero rows, and the spec's windows (window_keep: |i - j| < W, or j < S sinks). Lean, for long T on the CPU: no tape,
attention one head and 512 query rows at a time over the keys of the window only (a masked key has e = 0, so leaving
it out changes no integer), iexp by a lookup table of its 41 ln2 2^16 nonzero values (checked against R.iexp), E kept
as int8 (the head reads only the target groups' rows), the FFN and the head by blocks of 1024 rows.

    uv run python scripts/research/localwindow.py mass CKPT T N [yarn=L]
        attention mass beyond 256 / 512 / 1024 keys back per (layer, head), all heads global (sink key 0 excluded,
        queries at >= W), on N long train documents (data/next-pile long_docs.npy, not the evaluated ones):
        runs/localglobal_next6_mass_<ckpt>_T<T>.json; the per-head layouts "head<W>" read it.
    uv run python scripts/research/localwindow.py loss CKPT T N CONFIGS [yarn=L] [src=long|mix] [mass=FILE]
        [--check] [tag=NAME]
        loss by position bucket of every config on N held-out windows (src=long: the first T + 1 tokens of the
        valid documents of > T tokens of gutenberg / wikipedia / math / fineweb-edu / python, round robin; src=mix:
        random T + 1 windows of the mixed valid.bin, its loss mask), per-window results kept, so the paired
        standard error of every difference to base: runs/localglobal_next6_<tag>.json (rewritten after each window).
    uv run python scripts/research/localwindow.py heads MASS CONFIG OUT
        the window vector of a config (e.g. head512: 1 + NL H int64, S first) as the trainer's window_heads=FILE
        (.npy), from a mass file; prints the global heads per layer (the long-context phase's layout,
        docs/long_context_phase.md)
    uv run python scripts/research/localwindow.py table FILE...
        a loss run's configs against base and against their W = 1024 twins (paired mean +- standard error): with
        tables shorter than T or untrained distances, base itself degrades, so the twin isolates the window size.

CONFIGS, comma separated: base (every head global); layW (layers 4, 9, 10, 11 global, the rest local, window W);
headW (per head: the HEAD_LOCAL = 60 of 96 heads with the least attention mass beyond W keys back, from the mass
file at its largest measured W' <= W, local; the rest global);
optional suffix sS (S sinks, default 1, the trainer's default), e.g. base,lay256,lay512,head512,lay512s0,lay512s4.
"""
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from tern import intref as R  # noqa: E402
from tern import intref_hybrid as IH  # noqa: E402
from tern import intref_head2 as H2  # noqa: E402
from tern import intref_train as RT  # noqa: E402
I64 = np.int64
GLOBAL_LAYERS = (4, 9, 10, 11)
MASS_W = (256, 512, 1024)
HEAD_THR = 0.10         # (the mass mode's count of far-reaching heads)
HEAD_LOCAL = 60         # per-head layouts: this many heads local (pile5's per-head layout: 60 of 96)
BQ = 512                # query rows per attention block
NEXP = 41 * R.LN2_S     # iexp(d) = 0 for -d >= NEXP (z > 40)
EXP_TAB = R.iexp(-np.arange(NEXP, dtype=I64))


def iexp(d):
    """R.iexp(d) for d <= 0 by the table."""
    n = -d
    return np.where(n < NEXP, EXP_TAB[np.minimum(n, NEXP - 1)], 0)


class Model:
    def __init__(self, ck, yarn=None):
        from tern import intref_hybrid_decode as DEC
        cfg, par = DEC.load_params(ck)
        self.cfg, self.ck = cfg, ck
        self.yarn = cfg.yarn if yarn is None else (yarn, cfg.yarn[1] or 1024)
        self.qlevels = cfg.qlevels
        self.groups = cfg.groups
        self.W8, self.e, self.g = {}, {}, {}
        for n, _, _ in IH.mat_names(cfg):
            w = IH.w8(par[n])
            self.W8[n] = w.astype(np.int8) if n == "E" else w
            self.e[n] = par[n + ".e"]
        for n in IH.gain_names(cfg):
            self.g[n] = par[n].reshape(-1)
        self.par = par          # (kept only for the check: drop())
        self.tables = {}
        _, S, self.members = H2.check_groups(self.groups, cfg.V)

    def drop(self):
        self.par = None

    def c(self, T):
        f = self.cfg
        return IH.Cfg(f.V, f.D, f.NL, f.H, f.F, f.KVQ, 1, T, f.CQ, f.DI, f.D0, f.NG)

    def table(self, T):
        if T not in self.tables:
            L, t0 = self.yarn
            self.tables = {T: IH.rope_tables(T, self.cfg.DH, t0, L)}
        return self.tables[T]

    def nll(self, tok, tgt, win=None, stats=None):
        """-log p (Q16 ints, the two-level loss) of tgt (T,) after tok (T,); win = (W (NL, H), S) or None (all
        global); stats: a dict to accumulate the mass beyond MASS_W into."""
        T = len(tok)
        c = self.c(T)
        x = self.final(tok, win, stats)
        out = []
        for r0 in range(0, T, 1024):
            fq, fa, _ = RT.inorm(x[r0:r0 + 1024], self.g["gf"], c.D0)
            t = np.asarray(tgt[r0:r0 + 1024], I64)
            gl = H2.group_logits(fq, fa, self.W8["grp"], self.e["grp"])
            lg, _ = self.gathered(fq, fa, t)
            out.append(H2.loss2g(lg, gl, t, self.groups)[0])
        return np.concatenate(out)

    def final(self, tok, win=None, stats=None):
        """The residual stream after the last block (T, D) of tok (T,) (the head reads RT.inorm of it with gf)."""
        T = len(tok)
        c = self.c(T)
        D = c.D
        tk, tq = self.table(T)
        E8 = self.W8["E"]
        x = IH.clampc(IH.rshr(E8[tok].astype(I64) * self.e["E"][tok][:, None], 16), IH.I32MAX)
        if c.DI:
            x = IH.lin(np.zeros((T, c.DI), I64), np.zeros(T, I64), self.W8["proj"], self.e["proj"], 16, IH.I32MAX,
                       res=x)
        L0, t00 = self.yarn          # the global heads' own tables (rope_glob.npy; the heads with window 0 in win)
        gt = IH.glob_tables(T, c.DH, t00, L0, getattr(self.cfg, "ropeint", 1),
                            getattr(self.cfg, "rope_glob", IH.ROPE_GLOB_DEFAULT))
        for l in range(c.NL):
            hq, ha, _ = RT.inorm(x, self.g[f"{l}.ga"], c.D0)
            qkv = IH.lin(hq, ha, self.W8[f"{l}.qkv"], self.e[f"{l}.qkv"], 20, IH.QKV_MAX)
            z = None                 # (the output gate's z, cfg GATE: IH.gate_mul)
            if f"{l}.g" in self.W8:
                z = IH.lin(hq, ha, self.W8[f"{l}.g"], self.e[f"{l}.g"], 16, IH.Z_MAX)
            del hq
            gm = IH.glob_heads(win, l, c.H)
            lk = tk if gt is None else IH.layer_table(tk, gt[0], gm)
            lq = tq if gt is None else IH.layer_table(tq, gt[1], gm)
            q = IH.q_quant(IH.rope(qkv[:, :D], c, lq), c, self.qlevels)
            k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, lk), c)
            v = IH.kv_quant(qkv[:, 2 * D:], c)
            del qkv
            hw = None if win is None else win[0][l]
            O = attend(q, k, v, c, hw, 0 if win is None else win[1], None if stats is None else (stats, l))
            if z is not None:
                O = IH.gate_apply(O, IH.gate_mul(z), c.H)
            o8, ao = IH.quant(O)
            xm = IH.lin(o8, ao, self.W8[f"{l}.o"], self.e[f"{l}.o"], 16, IH.I32MAX, res=x)
            xs = []
            for r0 in range(0, T, 1024):
                xr = xm[r0:r0 + 1024]
                mq, ma, _ = RT.inorm(xr, self.g[f"{l}.gm"], c.D0)
                pp = IH.lin(mq, ma, self.W8[f"{l}.xy"], self.e[f"{l}.xy"], 16, IH.P_MAX)
                c8, ac, _ = IH.codes(pp, c)
                xy, axy = IH.pair(c8, ac, c)
                xs.append(IH.cube(xy, axy, self.W8[f"{l}.C"], self.e[f"{l}.C"], xr, c))
            x = np.concatenate(xs)
        return x

    def gathered(self, fq, fa, tgt):
        """H2.gathered_logits with E int8 (the members' rows cast per group)."""
        keep, g, _, idx = H2.target_rows(tgt, self.groups)
        eE = self.e["E"]
        lg = np.zeros(idx.shape, I64)
        for gg in np.unique(g[keep]):
            rows = np.nonzero(keep & (g == gg))[0]
            mem = idx[rows[0]]
            acc = IH.mm(fq[rows], self.W8["E"][mem].astype(I64).T)
            mult = R.rshr(fa[rows][:, None] * eE[mem][None, :], 24)
            lg[rows] = IH.clampc(R.rshr(acc * mult, 16), IH.I32MAX)
        return lg, idx


def attend(q, k, v, c, hw, sinks, stats=None):
    """IH.attend(q, k, v, IH.with_window(c, hw, sinks)) one head and BQ query rows at a time, each over the keys its
    window can keep (the sinks and the last W positions; all earlier ones for a global head)."""
    T, H, DH = c.T, c.H, c.DH
    qh, kh, vh = (a.reshape(T, H, DH).transpose(1, 0, 2) for a in (q, k, v))
    isq = IH.isq(DH)
    out = np.zeros((H, T, DH), I64)
    for h in range(H):
        w = 0 if hw is None else int(hw[h])
        for i0 in range(0, T, BQ):
            i1 = min(T, i0 + BQ)
            j0 = 0 if w == 0 else max(0, i0 - w + 1)
            keys = np.arange(j0, i1)
            if w and sinks and j0 > 0:
                keys = np.concatenate([np.arange(min(sinks, j0)), keys])
            i = np.arange(i0, i1)[:, None]
            j = keys[None, :]
            mask = j <= i
            if w:
                mask &= (i - j < w) | (j < sinks)
            S = IH.rshr(IH.mm(qh[h, i0:i1], kh[h, keys].T) * isq, 23)
            S = np.where(mask, S, np.iinfo(I64).min // 4)
            mx = S.max(-1, keepdims=True)
            e = np.where(mask, iexp(np.where(mask, S - mx, 0)), 0)
            del S
            Ss = e.sum(-1, keepdims=True)
            pr = ((e << 15) + (Ss >> 1)) // Ss
            del e
            out[h, i0:i1] = IH.mm(pr, vh[h, keys])
            if stats is not None:
                st, l = stats
                for W in MASS_W:
                    if i1 > W:
                        far = (i - j >= W) & (j >= 1)
                        rows = (i[:, 0] >= W)
                        st.setdefault(W, np.zeros((c.NL, H, 2)))
                        st[W][l, h, 0] += (pr * far)[rows].sum() / 32768.0
                        st[W][l, h, 1] += rows.sum()
    return IH.clampc(IH.rshr(out, 11).transpose(1, 0, 2).reshape(T, c.D), IH.I32MAX)


def swap_gb():
    s = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    used = s.split("used = ")[1].split()[0]
    return float(used.rstrip("MG")) / (1024.0 if used.endswith("M") else 1.0)


def rss_gb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30     # macOS: bytes


def guard():
    s = swap_gb()
    if s > 12.0:
        sys.exit(f"swap {s:.1f} GB > 12 GB: stopping")
    return s


def ck_name(ck):
    return os.path.basename(os.path.abspath(ck))


def docs_of(path, T):
    """[start, length] of the documents (ending with token 0) of > T tokens of a token file."""
    a = np.asarray(np.memmap(path, dtype=np.uint32, mode="r"))
    z = np.nonzero(a == 0)[0]
    st = np.concatenate([[0], z[:-1] + 1])
    L = z - st + 1
    keep = L > T
    return a, st[keep], L[keep]


def long_windows(T, N):
    """The first T + 1 tokens of held-out documents of > T tokens, round robin over the sources (src=long)."""
    from ternary.paths import DATA
    srcs = []
    for s in ("gutenberg", "wikipedia", "math", "fineweb-edu", "python"):
        a, st, L = docs_of(DATA / f"next-pile/valid_{s}.bin", T)
        order = np.random.default_rng(0).permutation(len(st))
        srcs.append([(s, int(st[o]), a[st[o]:st[o] + T + 1].astype(I64)) for o in order])
    out = []
    while len(out) < N and any(srcs):
        for lst in srcs:
            if lst and len(out) < N:
                out.append(lst.pop(0))
    return [(s, o, w, np.ones(T, bool)) for s, o, w in out]


def mix_windows(T, N):
    """Random T + 1 windows of the mixed valid.bin with its loss mask (src=mix)."""
    from ternary.paths import DATA
    a = np.memmap(DATA / "next-pile/valid.bin", dtype=np.uint32, mode="r")
    m = np.memmap(DATA / "next-pile/valid.mask.bin", dtype=np.uint8, mode="r")
    offs = np.random.default_rng(0).integers(0, len(a) - T - 1, N)
    return [("mix", int(o), np.asarray(a[o:o + T + 1], I64), np.asarray(m[o + 1:o + T + 1]) > 0) for o in offs]


def train_long_windows(T, N):
    """The first T + 1 tokens of N long train documents (long_docs.npy; for the mass, not evaluated)."""
    from ternary.paths import DATA
    d = np.load(DATA / "next-pile/long_docs.npy")
    d = d[d[:, 1] > T]
    a = np.memmap(DATA / "next-pile/train.bin", dtype=np.uint32, mode="r")
    pick = np.random.default_rng(1).choice(len(d), N, replace=False)
    return [np.asarray(a[d[p, 0]:d[p, 0] + T + 1], I64) for p in pick]


def layout(name, cfg, mass):
    """(window vector, description) of a config name."""
    for pre in ("lay", "head"):
        if name.startswith(pre):
            rest = name[len(pre):]
            W, _, s = rest.partition("s")
            W = int(W)
            sinks = int(s) if s else IH.SINKS
            if pre == "lay":
                return IH.window_layout(cfg.NL, cfg.H, window=W, glob=GLOBAL_LAYERS, sinks=sinks), \
                    f"layers {','.join(map(str, GLOBAL_LAYERS))} global, the rest local, W {W}, S {sinks}"
            assert mass is not None, f"{name}: needs mass=FILE (the mass mode's output)"
            have = sorted(int(x) for x in mass["frac"])
            mw = max([x for x in have if x <= W] or have[:1])
            fr = np.asarray(mass["frac"][str(mw)]).reshape(-1)
            w = np.zeros(fr.size, I64)
            w[np.argsort(fr, kind="stable")[:HEAD_LOCAL]] = W
            return IH.window_layout(cfg.NL, cfg.H, heads=w.reshape(cfg.NL, cfg.H), sinks=sinks), \
                f"per head: the {HEAD_LOCAL} of {w.size} heads with the least mass beyond {mw} keys back " \
                f"(T {mass['T']}) local, W {W}, S {sinks}"
    assert name == "base", name
    return None, "all global"


def check(m, wins):
    """The lean forward = Trainer.forward (the trainer's two-level loss, its window=) on a short window, base and
    local; the table iexp = R.iexp; the blocked attention = IH.attend with the spec's windows."""
    d = -np.arange(NEXP + 5, dtype=I64)
    assert np.array_equal(iexp(d), R.iexp(d))
    cfg = m.cfg
    T = 600
    c = m.c(T)
    r = np.random.default_rng(1)
    q, k, v = (r.integers(-2**12, 2**12, (T, cfg.D)) for _ in range(3))
    for hw, s in ((None, 0), (np.array([0, 64, 100, 0, 7, 600, 1, 64]), 1), (np.array([64] * 8), 3)):
        want = IH.attend(q, k, v, IH.with_window(c, hw, s))
        assert np.array_equal(attend(q, k, v, c, hw, s), want), ("attend", hw, s)
    T = 256                     # (Trainer.forward computes the full logits too: T V int64s, and a copy of E)
    c = m.c(T)
    w = wins[0][2][:T + 1]
    tok, tgt = w[:-1], w[1:]
    for vec in (None, IH.window_layout(cfg.NL, cfg.H, window=64, glob=GLOBAL_LAYERS, sinks=1)):
        tr = IH.Trainer(c, m.par, **{**IH.ckpt_kw(cfg), "yarn": m.yarn[0], "yarn_t0": m.yarn[1], "window": vec})
        want = tr.forward(tok, tgt)["loss"]
        del tr
        got = m.nll(tok, tgt, IH.window_split(vec, cfg.NL, cfg.H))
        assert np.array_equal(got, want), ("forward", vec is None, np.abs(got - want).max())
    print(f"check: attend == IH.attend; lean forward == Trainer.forward (T {T}, base and layers-local W 64 S 1); peak RSS "
          f"{rss_gb():.2f} GB", flush=True)


def buckets(T):
    B = [(0, 1024), (1024, 2048), (2048, 4096), (4096, 8192)]
    out = [(a, min(b, T)) for a, b in B if a < T]
    if T <= 1024:
        out = [(a, min(b, T)) for a, b in ((0, 256), (256, 512), (512, 1024)) if a < T]
    return out


def summarize(per, names, B):
    """Mean nll per bucket and its paired difference to base, mean +- standard error over the windows."""
    res = {}
    n = len(per["base"])
    for name in names:
        X = np.array(per[name])                     # (n, buckets + 1): all, then the buckets
        r = {"n": n, "mean": [round(float(x), 4) for x in X.mean(0)]}
        if name != "base":
            Dd = X - np.array(per["base"])
            r["diff"] = [round(float(x), 4) for x in Dd.mean(0)]
            r["se"] = [round(float(x), 4) for x in (Dd.std(0, ddof=1) / math.sqrt(n) if n > 1 else 0 * Dd[0])]
        res[name] = r
    return res


def twin(name):
    """The W = 1024 config of the same kind and sinks (lay256s0 -> lay1024s0), or None."""
    for pre in ("lay", "head"):
        if name.startswith(pre):
            W, sep, s = name[len(pre):].partition("s")
            return None if W == "1024" else f"{pre}1024{sep}{s}"
    return None


def table(path):
    """Every config of a loss run's json against base and against its W = 1024 twin: paired mean +- standard error
    over the windows, per column."""
    d = json.load(open(path))
    per = {n: np.array(x) for n, x in d["per_window"].items()}
    n = len(per["base"])
    cols = d["columns"]
    print(f"{path}: T {d['T']}, {n} windows ({d['src']}), yarn {d['yarn']}")
    print("  base                " + "  ".join(f"{c} {x:.4f}" for c, x in zip(cols, per["base"].mean(0))))
    for name, X in per.items():
        for ref in ("base", twin(name)):
            if name == "base" or ref not in per:
                continue
            Dd = X - per[ref]
            se = Dd.std(0, ddof=1) / math.sqrt(n)
            print(f"  {name:9s} - {ref:8s} " + "  ".join(f"{c} {m:+.4f}±{e:.4f}" for c, m, e in
                                                         zip(cols, Dd.mean(0), se)))


def main():
    from ternary.paths import RUNS
    if sys.argv[1] == "table":
        for f in sys.argv[2:]:
            table(f)
        return
    if sys.argv[1] == "heads":
        mass = json.load(open(sys.argv[2]))
        from tern import intref_hybrid_decode as DEC
        cfg, _ = DEC.load_params(mass["ckpt"])
        vec, desc = layout(sys.argv[3], cfg, mass)
        np.save(sys.argv[4], np.asarray(vec, I64))
        W = vec[1:].reshape(cfg.NL, cfg.H)
        print(f"{sys.argv[4]}: {desc}; mass of {mass['ckpt']} (T {mass['T']}, {mass['N']} documents)")
        print("global heads per layer:", [int((W[l] == 0).sum()) for l in range(cfg.NL)])
        print("global (layer.head):", ",".join(f"{l}.{h}" for l in range(cfg.NL) for h in range(cfg.H) if W[l, h] == 0))
        return
    mode, CK, T, N = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    opts = dict(a.split("=", 1) for a in sys.argv[5:] if "=" in a and not a.startswith("-"))
    yarn = int(opts["yarn"]) if "yarn" in opts else None
    t0 = time.time()
    m = Model(CK, yarn)
    cfg = m.cfg
    print(f"{CK}: qlevels {m.qlevels}, yarn {m.yarn}, NG {cfg.NG}, T {T}; loaded {time.time() - t0:.0f}s, "
          f"RSS {rss_gb():.2f} GB, swap {guard():.1f} GB", flush=True)
    if mode == "mass":
        m.drop()
        st = {}
        for wi, w in enumerate(train_long_windows(T, N)):
            m.nll(w[:-1], w[1:], None, st)
            print(f"  window {wi + 1}/{N} ({time.time() - t0:.0f}s, swap {guard():.1f} GB)", flush=True)
        frac = {str(W): (st[W][..., 0] / np.maximum(st[W][..., 1], 1)).round(4).tolist() for W in MASS_W if W in st}
        for W in st:
            fr = np.asarray(frac[str(W)])
            print(f"beyond {W}: per layer {np.round(fr.mean(1), 3).tolist()}; heads > {HEAD_THR}: "
                  f"{(fr > HEAD_THR).sum()} of {fr.size}", flush=True)
        out = RUNS / f"localglobal_next6_mass_{ck_name(CK)}_T{T}.json"
        json.dump({"ckpt": CK, "T": T, "N": N, "yarn": list(m.yarn), "frac": frac}, open(out, "w"), indent=1)
        print("wrote", out)
        return
    names = sys.argv[5].split(",")
    assert names[0] == "base"
    src = opts.get("src", "long")
    mass = json.load(open(opts["mass"])) if "mass" in opts else None
    wins = (long_windows if src == "long" else mix_windows)(T, N)
    if "--check" in sys.argv:
        check(m, wins)
    m.drop()
    lays = {n: layout(n, cfg, mass) for n in names}
    for n in names:
        print(f"  {n}: {lays[n][1]}", flush=True)
    B = buckets(T)
    per = {n: [] for n in names}
    tag = opts.get("tag", f"{ck_name(CK)}_T{T}_{src}")
    out = RUNS / f"localglobal_next6_{tag}.json"
    for wi, (s, o, w, mk) in enumerate(wins):
        for n in names:
            vec = lays[n][0]
            lv = m.nll(w[:-1], w[1:], IH.window_split(vec, cfg.NL, cfg.H)) / 65536.0
            row = [float(lv[mk].mean())] + [float(lv[a:b][mk[a:b]].mean()) for a, b in B]
            per[n].append(row)
        res = summarize(per, names, B)
        cols = ["all"] + [f"{a}-{b}" for a, b in B]
        print(f"after {wi + 1}/{len(wins)} windows ({s}; {time.time() - t0:.0f}s, RSS {rss_gb():.2f} GB, "
              f"swap {guard():.1f} GB):", flush=True)
        for n in names:
            r = res[n]
            if n == "base":
                print("  base         " + "  ".join(f"{c} {x:.4f}" for c, x in zip(cols, r["mean"])), flush=True)
            else:
                print(f"  {n:12s} " + "  ".join(f"{c} {d:+.4f}±{e:.4f}" for c, d, e in zip(cols, r["diff"], r["se"])),
                      flush=True)
        json.dump({"ckpt": CK, "T": T, "N": N, "src": src, "yarn": list(m.yarn), "qlevels": m.qlevels,
                   "columns": cols, "configs": {n: lays[n][1] for n in names},
                   "windows": [(s, o) for s, o, _, _ in wins[:wi + 1]], "res": res, "per_window": per},
                  open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
