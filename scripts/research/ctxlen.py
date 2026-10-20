"""Context length past training (1024): loss by position at T = 2048 / 4096 on book text, exact integer forward,
RoPE plain / position interpolation (PI) / NTK-aware base / YaRN (by-parts + temperature on q)."""
import math, sys, time, json
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))  # the repo (tern/, bilinear/)
from bilinear.core import Model
from tern import intref_hybrid as IH
from tern import intref_train as RT
from ternary.paths import DATA, RUNS
I64 = np.int64
CK = sys.argv[1]; T = int(sys.argv[2]); N = int(sys.argv[3]); MODES = sys.argv[4].split(",")
m = Model.load(CK); c0 = m.cfg; DH = c0.D // c0.H; hd = DH // 2; L0 = 1024
text = open(DATA / "mix/text/gutenberg.valid.txt").read()
ids = np.array(m.tok.encode(text), I64)
rng = np.random.default_rng(0)
wins = [ids[o:o + T + 1] for o in rng.integers(0, len(ids) - T - 1, N)]

def table(mode, scale=1.0):
    th = np.array([math.exp(-float(2 * j) / DH * math.log(10000.0)) for j in range(hd)])
    s = T / L0; mag = 1.0
    if mode == "pi": th = th / s
    elif mode == "ntk": th = np.array([math.exp(-float(2 * j) / DH * math.log(10000.0 * s ** (DH / (DH - 2)))) for j in range(hd)])
    elif mode == "yarn":
        r = L0 / (2 * math.pi / th); g = np.clip((r - 1) / (32 - 1), 0, 1)
        th = (1 - g) * th / s + g * th
    t = np.zeros((T, hd, 2), I64)
    for pp in range(T):
        for j in range(hd):
            a = float(pp) * float(th[j])
            t[pp, j, 0] = round(math.cos(a) * 16384.0 * scale); t[pp, j, 1] = round(math.sin(a) * 16384.0 * scale)
    return t

def attend(q, k, v, c):
    """IH.attend one head at a time (the same integer ops; memory / H)."""
    from tern import intref as R
    qh, kh, vh = IH.heads(q, c), IH.heads(k, c), IH.heads(v, c)
    T_ = c.T; mask = np.tril(np.ones((T_, T_), dtype=bool)); out = np.zeros(qh.shape, I64)
    for h in range(c.H):
        S = IH.rshr(IH.mm(qh[0, h], kh[0, h].T) * IH.isq(c.DH), 23)
        S = np.where(mask, S, np.iinfo(I64).min // 4)
        e = np.where(mask, R.iexp(np.where(mask, S - S.max(-1, keepdims=True), 0)), 0); del S
        Ss = e.sum(-1, keepdims=True)
        pr = ((e << 15) + (Ss >> 1)) // Ss; del e
        out[0, h] = IH.mm(pr, vh[0, h])
    return IH.clampc(IH.unheads(IH.rshr(out, 11), c), IH.I32MAX)

def fwd(x_ids, tq, tk):
    T_ = len(x_ids)
    c = IH.Cfg(c0.V, c0.D, c0.NL, c0.H, c0.F, c0.KVQ, 1, min(T_, 1024), c0.CQ, D0=c0.D0); D = c.D
    c.T = c.N = T_                  # (Cfg's T <= 1024 bounds the training backward; the forward's sums hold at any T)
    x = IH.embed(m.W8["E"], m.e["E"], x_ids)
    for l in range(c.NL):
        hq, ha, _ = RT.inorm(x, m.g[f"{l}.ga"], c.D0)
        qkv = IH.lin(hq, ha, m.W8[f"{l}.qkv"], m.e[f"{l}.qkv"], 20, IH.QKV_MAX)
        q = IH.rope(qkv[:, :D], c, tq[:T_])
        k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, tk[:T_]), c)
        v = IH.kv_quant(qkv[:, 2 * D:], c)
        o8, ao = IH.quant(attend(q, k, v, c))
        xm = IH.lin(o8, ao, m.W8[f"{l}.o"], m.e[f"{l}.o"], 16, IH.I32MAX, res=x)
        xs = []
        for r0 in range(0, T_, 1024):              # the FFN by rows (memory)
            xr = xm[r0:r0 + 1024]
            mq, ma, _ = RT.inorm(xr, m.g[f"{l}.gm"], c.D0)
            p = IH.lin(mq, ma, m.W8[f"{l}.xy"], m.e[f"{l}.xy"], 16, IH.P_MAX)
            c8, ac, _ = IH.codes(p, c)
            xy, axy = IH.pair(c8, ac, c)
            xs.append(IH.cube(xy, axy, m.W8[f"{l}.C"], m.e[f"{l}.C"], xr, c))
        x = np.concatenate(xs)
    out = []
    for r0 in range(0, T_, 1024):
        fq, fa, _ = RT.inorm(x[r0:r0 + 1024], m.g["gf"], c.D0)
        lg = IH.lin(fq, fa, m.W8["E"], m.e["E"], 16, IH.I32MAX).astype(np.float64) / 65536.0
        mx = lg.max(-1, keepdims=True)
        out.append((lg - mx - np.log(np.exp(lg - mx).sum(-1, keepdims=True))).astype(np.float32))
    return np.concatenate(out)

assert np.array_equal(table("plain")[:64], IH.rope_table(64, DH))
_c = IH.Cfg(c0.V, c0.D, c0.NL, c0.H, c0.F, c0.KVQ, 1, 64, c0.CQ, D0=c0.D0)
_r = np.random.default_rng(1); _q, _k, _v = (_r.integers(-2**12, 2**12, (64, c0.D)) for _ in range(3))
assert np.array_equal(attend(_q, _k, _v, _c), IH.attend(_q, _k, _v, _c))
B = [(0, 256), (256, 512), (512, 1024), (1024, 1536), (1536, 2048), (2048, 3072), (3072, 4096), (4096, 6144), (6144, 8192)]
B = [b for b in B if b[1] <= T]
res = {}
for mode in MODES:
    t0 = time.time()
    tk = table(mode)
    tq = table(mode, (0.1 * math.log(T / L0) + 1) ** 2) if mode == "yarn" else tk
    nll = np.zeros(T)
    for w in wins:
        lp = fwd(w[:-1], tq, tk); nll += -lp[np.arange(T), w[1:]]
    nll /= N
    res[mode] = {f"{a}-{b}": round(float(nll[a:b].mean()), 4) for a, b in B}
    print(f"{mode:6s} " + "  ".join(f"{k}: {v:.3f}" for k, v in res[mode].items()) + f"   ({time.time()-t0:.0f}s)", flush=True)
json.dump({"ckpt": CK, "T": T, "N": N, "res": res}, open(RUNS / f"ctxlen_T{T}.json", "w"), indent=1)
