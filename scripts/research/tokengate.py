"""TokenGate-style skimming (token-gate-llms/TokenGate) on the integer hybrid: after a gate layer G every layer sees
only K kept "document" tokens plus the never-pruned suffix, at their original RoPE positions; loss on the suffix.
Exact integer forward (the spec's ops, as scripts/research/ctxlen.py), numpy CPU. docs/tokengate.md has the results.

A window of T tokens: doc = [0, T - Q), suffix = [T - Q, T). Layers 0..G run on all T rows; above G the rows are the
kept doc tokens + the suffix (pruned tokens get no compute and no K / V above G, as TokenGate's phase 2). Position 0
is always kept (an attention sink) and counts in K. Selections:
  recent   the last K - 1 doc tokens                     random  K - 1 uniform
  attn     top by layer G's attention mass from the suffix's queries (summed over heads; query-aware, training-free)
  oracle   top by the attention mass the suffix's queries put on each doc token in layers G+1.. of the full forward
           (not computable before those layers run: what a gate would imitate)
  gate     a learned per-token gate: ridge regression from layer G's (rms-normalized) state of the token and its
           distance to the suffix, onto log(1 + oracle mass); fit on separate windows (stage fit), query-agnostic
  gatec    the same gate without the distance features (content only)
  K = 0: the doc dropped above G entirely.
Eval windows come from the first 70% of each book, the gate's fit windows from the last 30%.

usage:
  tokengate.py fit  CKPT --npz BOOKS.npz | --text FILE  --T 2048 --Q 512 --G 1 --n 32 [--shard i/n] --out DIR
  tokengate.py eval CKPT (same data) --T 2048 --Q 512 --G 1 --n 24 --K 0,64,256,512 [--shard i/n] --out DIR
  tokengate.py report --out DIR --T 2048 --Q 512 --G 1
(eval fits the gate from every fit shard in DIR; run the shards of a stage in parallel, one process per core)
"""
import argparse, glob, json, math, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the repo (tern/, bilinear/)
from tern import intref as R
from tern import intref_hybrid as IH
from tern import intref_train as RT
I64 = np.int64

ap = argparse.ArgumentParser()
ap.add_argument("stage", choices=["fit", "eval", "report"])
ap.add_argument("ckpt", nargs="?")
ap.add_argument("--npz"); ap.add_argument("--text")
ap.add_argument("--T", type=int, default=2048); ap.add_argument("--Q", type=int, default=512)
ap.add_argument("--G", type=int, default=1); ap.add_argument("--n", type=int, default=24)
ap.add_argument("--K", default="0,64,256,512"); ap.add_argument("--shard", default="0/1")
ap.add_argument("--lam", type=float, default=1.0); ap.add_argument("--out", required=True)
A = ap.parse_args()
T, Q, G = A.T, A.Q, A.G; S = T - Q
OUT = Path(A.out); OUT.mkdir(parents=True, exist_ok=True)
TAG = f"T{T}_Q{Q}_G{G}"


def report():
    nll = {}
    for f in sorted(glob.glob(str(OUT / f"eval_{TAG}_s*.json"))):
        for a, v in json.load(open(f))["nll"].items():
            nll.setdefault(a, []).extend(v)
    ov = {}
    for f in sorted(glob.glob(str(OUT / f"eval_{TAG}_s*.json"))):
        for a, v in json.load(open(f)).get("overlap", {}).items():
            ov.setdefault(a, []).extend(v)
    full = np.array(nll["full"]); n = len(full)
    gap = (np.array(nll["none0"]) - full).mean() if "none0" in nll else float("nan")
    print(f"T={T} doc={S} suffix={Q} G={G}, {n} windows: suffix loss (nats); Δ vs full (paired, ± s.e.); "
          f"share of the doc's gain kept; top-K overlap with oracle")
    for a, v in nll.items():
        d = np.array(v) - full
        o = f"  {np.mean(ov[a]):4.0%}" if a in ov else ""
        print(f"  {a:10s} {np.mean(v):.4f}  {d.mean():+.4f} ± {d.std() / math.sqrt(n):.4f}  {1 - d.mean() / gap:4.0%}{o}")


if A.stage == "report":
    report(); sys.exit()

from bilinear.core import Model
m = Model.load(A.ckpt); c0 = m.cfg
tk, tq = IH.rope_tables(T, c0.D // c0.H, 1024, yarn=T if T > 1024 else 0)
if A.npz:
    books = [b.astype(I64) for b in np.load(A.npz).values()]
else:
    from ternary.paths import DATA
    books = [np.array(m.tok.encode(open(A.text or DATA / "mix/text/gutenberg.valid.txt").read()), I64)]
lo, hi = (0.0, 0.7) if A.stage == "eval" else (0.7, 1.0)
rng = np.random.default_rng(0 if A.stage == "eval" else 1)
wins = []
while len(wins) < A.n:
    b = books[rng.integers(len(books))]
    a0, a1 = int(len(b) * lo), int(len(b) * hi) - T - 1
    if a1 > a0:
        o = rng.integers(a0, a1); wins.append(b[o:o + T + 1])
SH, NSH = (int(v) for v in A.shard.split("/"))
wins = list(enumerate(wins))[SH::NSH]


def cfg(n):
    c = IH.Cfg(c0.V, c0.D, c0.NL, c0.H, c0.F, c0.KVQ, 1, min(n, 1024), c0.CQ, D0=c0.D0)
    c.T = c.N = n             # (Cfg's T <= 1024 bounds the training backward; the forward's sums hold at any T)
    return c


def attend(q, k, v, c, mass_from=None):
    """IH.attend one head at a time; with mass_from = r also the probability (Q15) rows r.. put on each key."""
    qh, kh, vh = IH.heads(q, c), IH.heads(k, c), IH.heads(v, c)
    n = c.T; mask = np.tril(np.ones((n, n), dtype=bool)); out = np.zeros(qh.shape, I64); mass = np.zeros(n, I64)
    for h in range(c.H):
        Sc = IH.rshr(IH.mm(qh[0, h], kh[0, h].T) * IH.isq(c.DH), 23)
        Sc = np.where(mask, Sc, np.iinfo(I64).min // 4)
        e = np.where(mask, R.iexp(np.where(mask, Sc - Sc.max(-1, keepdims=True), 0)), 0); del Sc
        Ss = e.sum(-1, keepdims=True)
        pr = ((e << 15) + (Ss >> 1)) // Ss; del e
        if mass_from is not None:
            mass += pr[mass_from:].sum(0)
        out[0, h] = IH.mm(pr, vh[0, h])
    return IH.clampc(IH.unheads(IH.rshr(out, 11), c), IH.I32MAX), mass


def layer(l, x, pos, mass_from=None):
    """One block on rows x at RoPE positions pos (increasing, so causal by row order)."""
    c = cfg(len(x)); D = c.D
    hq, ha, _ = RT.inorm(x, m.g[f"{l}.ga"], c.D0)
    qkv = IH.lin(hq, ha, m.W8[f"{l}.qkv"], m.e[f"{l}.qkv"], 20, IH.QKV_MAX)
    q = IH.rope(qkv[:, :D], c, tq[pos])
    k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, tk[pos]), c)
    v = IH.kv_quant(qkv[:, 2 * D:], c)
    a, mass = attend(q, k, v, c, mass_from)
    o8, ao = IH.quant(a)
    xm = IH.lin(o8, ao, m.W8[f"{l}.o"], m.e[f"{l}.o"], 16, IH.I32MAX, res=x)
    xs = []
    for r0 in range(0, len(x), 1024):              # the FFN by rows (memory)
        xr = xm[r0:r0 + 1024]
        mq, ma, _ = RT.inorm(xr, m.g[f"{l}.gm"], c.D0)
        p = IH.lin(mq, ma, m.W8[f"{l}.xy"], m.e[f"{l}.xy"], 16, IH.P_MAX)
        c8, ac, _ = IH.codes(p, c)
        xy, axy = IH.pair(c8, ac, c)
        xs.append(IH.cube(xy, axy, m.W8[f"{l}.C"], m.e[f"{l}.C"], xr, c))
    return np.concatenate(xs), mass


def head_nll(x, targets):
    fq, fa, _ = RT.inorm(x, m.g["gf"], c0.D0)
    lg = IH.lin(fq, fa, m.W8["E"], m.e["E"], 16, IH.I32MAX).astype(np.float64) / 65536.0
    mx = lg.max(-1, keepdims=True)
    lp = lg - mx - np.log(np.exp(lg - mx).sum(-1, keepdims=True))
    return -lp[np.arange(len(targets)), targets]


def upper(x, pos, mass_from=None):
    mass = np.zeros(len(x), I64)
    for l in range(G + 1, c0.NL):
        x, ms = layer(l, x, pos, mass_from)
        if mass_from is not None:
            mass += ms
    return x, mass


def lower(ids):
    x = IH.embed(m.W8["E"], m.e["E"], ids)
    for l in range(G + 1):
        x, mass = layer(l, x, np.arange(T), mass_from=S if l == G else None)
    return x, mass


def features(xg, pos=True):
    """The gate's input for doc tokens 1..S-1: layer G's state, rms-normalized, (+ the distance to the suffix)."""
    f = xg[1:S].astype(np.float64)
    f /= np.sqrt((f * f).mean(-1, keepdims=True)) + 1e-9
    cols = [f, np.ones((S - 1, 1))]
    if pos:
        dist = (S - np.arange(1, S)).astype(np.float64)[:, None]
        cols += [np.log(dist), dist / S, 1.0 / dist]
    return np.concatenate(cols, -1)


def target(om):
    t = np.log1p(om[1:S].astype(np.float64))
    return t - t.mean()


# the per-head attend against the spec's, on a small case
_c = cfg(64); _r = np.random.default_rng(1); _q, _k, _v = (_r.integers(-2**12, 2**12, (64, c0.D)) for _ in range(3))
assert np.array_equal(attend(_q, _k, _v, _c)[0], IH.attend(_q, _k, _v, _c))

t0 = time.time()
if A.stage == "fit":
    xs, oms = [], []
    for wi, w in wins:
        xg, _ = lower(w[:-1])
        _, om = upper(xg, np.arange(T), mass_from=S)
        xs.append(xg[:S].astype(np.int32)); oms.append(om[:S])
        print(f"fit window {wi} ({time.time() - t0:.0f}s)", flush=True)
    np.savez(OUT / f"fit_{TAG}_s{SH}of{NSH}.npz", x=np.stack(xs), om=np.stack(oms))
    sys.exit()

# eval: the gates (ridge on every fit shard's windows)
fits = sorted(glob.glob(str(OUT / f"fit_{TAG}_s*.npz")))
gates = {}
if fits:
    FX = [d for f in fits for d in [np.load(f)]]
    for name, pos in (("gate", True), ("gatec", False)):
        X = np.concatenate([features(x, pos) for d in FX for x in d["x"]])
        y = np.concatenate([target(om) for d in FX for om in d["om"]])
        gates[name] = (np.linalg.solve(X.T @ X + A.lam * len(X) / 1000 * np.eye(X.shape[1]), X.T @ y), pos)
        print(f"{name}: fit on {len(y)} tokens, r = {np.corrcoef(X @ gates[name][0], y)[0, 1]:.3f}", flush=True)
KS = [int(k) for k in A.K.split(",")]
SEL = ["recent", "random", "attn", "oracle"] + list(gates)
arms = ["full"] + [f"{s}{k}" for k in KS for s in (("none",) if k == 0 else SEL)]
nll = {a: [] for a in arms}; overlap = {}
for wi, w in wins:
    ids, tgt = w[:-1], w[1:][S:]
    xg, am = lower(ids)
    xf, om = upper(xg, np.arange(T), mass_from=S)
    nll["full"].append(float(head_nll(xf[S:], tgt).mean()))
    score = {"attn": am[1:S], "oracle": om[1:S]}
    for name, (wt, pos) in gates.items():
        score[name] = features(xg, pos) @ wt
    cand = np.arange(1, S)
    for a in arms[1:]:
        k = int("".join(ch for ch in a if ch.isdigit())); s = a.rstrip("0123456789")
        if k == 0:
            keep = np.zeros(0, I64)
        else:
            if s == "recent":
                sel = cand[-(k - 1):]
            elif s == "random":
                sel = np.random.default_rng(wi).choice(cand, k - 1, replace=False)
            else:
                sel = cand[np.argsort(-score[s], kind="stable")[:k - 1]]
            orc = set(cand[np.argsort(-score["oracle"], kind="stable")[:k - 1]].tolist())
            overlap.setdefault(a, []).append(len(orc & set(sel.tolist())) / (k - 1))
            keep = np.sort(np.concatenate([[0], sel]))
        rows = np.concatenate([keep, np.arange(S, T)])
        xu, _ = upper(xg[rows], rows)
        nll[a].append(float(head_nll(xu[len(keep):], tgt).mean()))
    print(f"window {wi} ({time.time() - t0:.0f}s): " + "  ".join(f"{a} {nll[a][-1]:.3f}" for a in arms), flush=True)
json.dump({"T": T, "Q": Q, "G": G, "win": [wi for wi, _ in wins], "nll": nll, "overlap": overlap},
          open(OUT / f"eval_{TAG}_s{SH}of{NSH}.json", "w"), indent=1)
