"""Local / global attention on a trained hybrid, no training: the exact integer forward (tern/intref_hybrid.py Trainer,
the checkpoint's own RoPE / YaRN tables) with some layers or heads restricted to a sliding window of W keys, loss by
position bucket on long book windows (docs/next_pretraining.md "Local / global attention").

    uv run python scripts/research/localglobal.py CKPT T N W CONFIG[;CONFIG...]

CONFIG: name=spec, spec a comma list of L (layer L local) or L.H (head H of layer L local); "base" = none local.
Prints per config the loss by bucket and its difference to base; writes runs/localglobal_T{T}_W{W}.json."""
import json, sys, time
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from tern import intref as R
from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as DEC
from ternary.paths import DATA, RUNS
I64 = np.int64
CK, T, N, W = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
CONFIGS = [c.split("=", 1) for c in sys.argv[5].split(";")]
cfg, par = DEC.load_params(CK)
yarn, t0 = DEC.rope_of(CK)
for a in sys.argv[6:]:                         # yarn=L: YaRN tables for L positions instead of the checkpoint's own
    if a.startswith("yarn="):
        yarn, t0 = int(a.split("=")[1]), (t0 or 1024)
from tokenizers import Tokenizer
import os
tokp = os.path.join(os.path.dirname(os.path.abspath(CK)), "tokenizer.json")
tok = Tokenizer.from_file(tokp)
text = open(DATA / "mix/text/gutenberg.valid.txt", encoding="utf-8", errors="ignore").read()
ids = np.array(tok.encode(text).ids, I64)
rng = np.random.default_rng(0)
wins = [ids[o:o + T + 1] for o in rng.integers(0, len(ids) - T - 1, N)]

STATE = {"layer": 0, "local": set()}          # local: {(layer, head)}


def wattend(q, k, v, c):
    """IH.attend one head at a time, heads in STATE['local'] of the current layer masked to the last W keys."""
    L = STATE["layer"] % c.NL
    STATE["layer"] += 1
    qh, kh, vh = IH.heads(q, c), IH.heads(k, c), IH.heads(v, c)
    Tn = qh.shape[2]
    i = np.arange(Tn)[:, None]; j = np.arange(Tn)[None, :]
    causal = j <= i
    window = causal & (i - j < W)
    out = np.zeros(qh.shape[:3] + (vh.shape[-1],), I64)
    for h in range(c.H):
        mask = window if (L, h) in STATE["local"] else causal
        S = IH.rshr(IH.mm(qh[0, h], kh[0, h].T) * IH.isq(c.DH), 23)
        S = np.where(mask, S, np.iinfo(I64).min // 4)
        e = np.where(mask, R.iexp(np.where(mask, S - S.max(-1, keepdims=True), 0)), 0); del S
        Ss = e.sum(-1, keepdims=True)
        pr = ((e << 15) + (Ss >> 1)) // Ss; del e
        out[0, h] = IH.mm(pr, vh[0, h])
    return IH.clampc(IH.unheads(IH.rshr(out, 11), c), IH.I32MAX)


# the unmasked version is the spec's attention bit for bit
_c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, 64, cfg.CQ, D0=cfg.D0)
_r = np.random.default_rng(1); _q, _k, _v = (_r.integers(-2**12, 2**12, (64, cfg.D)) for _ in range(3))
STATE["local"] = set()
assert np.array_equal(wattend(_q, _k, _v, _c), IH.attend(_q, _k, _v, _c))
IH.attend = wattend


def nll_of(window):
    """Trainer.forward's integer ops without the tape (memory), the FFN and the head by blocks of 1024 rows."""
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ, D0=cfg.D0)
    tr = IH.Trainer(c, par, yarn=yarn, yarn_t0=t0)
    STATE["layer"] = 0
    D = c.D
    tok_ = np.asarray(window[:-1], I64)
    x = IH.embed(tr.W8("E"), tr.e("E"), tok_)
    for l in range(c.NL):
        hq, ha, _ = IH.RT.inorm(x, tr.g(f"{l}.ga"), c.D0)
        qkv = IH.lin(hq, ha, tr.W8(f"{l}.qkv"), tr.e(f"{l}.qkv"), 20, IH.QKV_MAX)
        q = IH.rope(qkv[:, :D], c, getattr(tr, "tableq", tr.table))
        k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, tr.table), c)
        v = IH.kv_quant(qkv[:, 2 * D:], c)
        del qkv, hq
        o8, ao = IH.quant(wattend(q, k, v, c))
        xm = IH.lin(o8, ao, tr.W8(f"{l}.o"), tr.e(f"{l}.o"), 16, IH.I32MAX, res=x)
        xs = []
        for r0 in range(0, T, 1024):
            xr = xm[r0:r0 + 1024]
            mq, ma, _ = IH.RT.inorm(xr, tr.g(f"{l}.gm"), c.D0)
            pp = IH.lin(mq, ma, tr.W8(f"{l}.xy"), tr.e(f"{l}.xy"), 16, IH.P_MAX)
            c8, ac, _ = IH.codes(pp, c)
            xy, axy = IH.pair(c8, ac, c)
            xs.append(IH.cube(xy, axy, tr.W8(f"{l}.C"), tr.e(f"{l}.C"), xr, c))
        x = np.concatenate(xs)
    out = []
    for r0 in range(0, T, 1024):
        fq, fa, _ = IH.RT.inorm(x[r0:r0 + 1024], tr.g("gf"), c.D0)
        lg = IH.lin(fq, fa, tr.W8("E"), tr.e("E"), 16, IH.I32MAX).astype(np.float64) / 65536.0
        mx = lg.max(-1, keepdims=True)
        out.append(lg - mx - np.log(np.exp(lg - mx).sum(-1, keepdims=True)))
    lp = np.concatenate(out)
    return -lp[np.arange(T), window[1:]]


def nll_ref(window):
    """The Trainer's own forward (for the check that nll_of equals it)."""
    c = IH.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, len(window) - 1, cfg.CQ, D0=cfg.D0)
    tr = IH.Trainer(c, par, yarn=yarn, yarn_t0=t0)
    STATE["layer"] = 0
    lg = tr.forward(np.asarray(window[:-1], I64), np.zeros(len(window) - 1, I64))["logits"].astype(np.float64) / 65536.0
    mx = lg.max(-1, keepdims=True)
    lp = lg - mx - np.log(np.exp(lg - mx).sum(-1, keepdims=True))
    return -lp[np.arange(len(window) - 1), window[1:]]


def parse(spec):
    s = set()
    for x in filter(None, spec.split(",")):
        if "." in x:
            l, h = x.split("."); s.add((int(l), int(h)))
        else:
            s |= {(int(x), h) for h in range(cfg.H)}
    return s


if "--nocheck" not in sys.argv:
    _T = T; T = 256; STATE["local"] = set()
    assert np.allclose(nll_of(wins[0][:257]), nll_ref(wins[0][:257])), "lean forward != Trainer.forward"
    T = _T
B = [(0, 1024), (1024, 2048), (2048, 3072), (3072, 4096), (4096, 6144), (6144, 8192)]
B = [b for b in B if b[1] <= T]
res = {}
sums = {name: np.zeros(T) for name, _ in CONFIGS}
t1 = time.time()
for wi, w in enumerate(wins):                  # windows outer: running results after every window
    for name, spec in CONFIGS:
        STATE["local"] = parse(spec if spec != "base" else "")
        sums[name] += nll_of(w)
    n = wi + 1
    for name, spec in CONFIGS:
        nll = sums[name] / n
        res[name] = {"local": spec, "all": round(float(nll.mean()), 4),
                     **{f"{a}-{b}": round(float(nll[a:b].mean()), 4) for a, b in B}}
    print(f"after {n}/{len(wins)} windows ({time.time() - t1:.0f}s):", flush=True)
    base = res[CONFIGS[0][0]]
    for name, _ in CONFIGS:
        r = res[name]
        d = "  ".join(f"{k} {r[k] - base[k]:+.4f}" for k in r if k != "local")
        print(f"  {name:12s} all {r['all']:.4f}   diff: {d}", flush=True)
json.dump({"ckpt": CK, "T": T, "N": N, "W": W, "yarn": [yarn, t0], "res": res},
          open(RUNS / f"localglobal_T{T}_W{W}_y{yarn}.json", "w"), indent=1)
