"""Trit-quantized queries: q after RoPE quantized per head vector like K (levels L: -L..L times round(max/L); L=1:
the ternary absmean rule), exact integer forward; held-out loss (256- and 1024-token windows), recitation, facts."""
import sys, time, types, json
import numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))  # the repo (tern/, bilinear/)
from bilinear.core import Model
from bilinear import sparsity as BS
from tern import intref_hybrid as IH
from tern import intref_train as RT
from ternary.paths import RUNS
I64 = np.int64
m = Model.load(sys.argv[1] if len(sys.argv) > 1 else str(RUNS / "mix-d768-l12-v3-decay100m/step_268556")); c0 = m.cfg

def qquant(q, L):
    cf = types.SimpleNamespace(H=c0.H, DH=c0.D // c0.H, KVQ=L)
    return IH.ternary(q, cf) if L == 1 else IH.levels(q, cf)

class QModel:
    def __init__(self, L): self.L, self.tok, self.cfg, self.ckpt = L, m.tok, m.cfg, m.ckpt
    def encode(self, t): return m.encode(t)
    def forward(self, ids, xy_hook=None, rows=None):
        T = len(ids)
        c = IH.Cfg(c0.V, c0.D, c0.NL, c0.H, c0.F, c0.KVQ, 1, T, c0.CQ, D0=c0.D0); D = c.D
        table = m.rope(T)
        x = IH.embed(m.W8["E"], m.e["E"], np.asarray(ids, I64))
        for l in range(c.NL):
            hq, ha, _ = RT.inorm(x, m.g[f"{l}.ga"], c.D0)
            qkv = IH.lin(hq, ha, m.W8[f"{l}.qkv"], m.e[f"{l}.qkv"], 20, IH.QKV_MAX)
            q = IH.rope(qkv[:, :D], c, table)
            if self.L: q = qquant(q, self.L)
            k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, table), c)
            v = IH.kv_quant(qkv[:, 2 * D:], c)
            o8, ao = IH.quant(IH.attend(q, k, v, c))
            xm = IH.lin(o8, ao, m.W8[f"{l}.o"], m.e[f"{l}.o"], 16, IH.I32MAX, res=x)
            mq, ma, _ = RT.inorm(xm, m.g[f"{l}.gm"], c.D0)
            p = IH.lin(mq, ma, m.W8[f"{l}.xy"], m.e[f"{l}.xy"], 16, IH.P_MAX)
            c8, ac, _ = IH.codes(p, c)
            xy, axy = IH.pair(c8, ac, c)
            x = IH.cube(xy, axy, m.W8[f"{l}.C"], m.e[f"{l}.C"], xm, c)
        fq, fa, _ = RT.inorm(x, m.g["gf"], c.D0)
        return IH.lin(fq, fa, m.W8["E"], m.e["E"], 16, IH.I32MAX), None, x

# the plain (L=0) wrapper reproduces Model.forward bit for bit
ids = list(range(5, 40))
assert np.array_equal(QModel(0).forward(ids)[0], m.forward(ids)[0])
ev256 = BS.windows_of("data/mix/valid.bin", 32, 256, 0)
ev1k = BS.windows_of("data/mix/valid.bin", 6, 1024, 5)
passages = [(m.encode(a), m.tok.encode(b)) for a, b in BS.PASSAGES]
tasks = BS.load_tasks(m)
res = {}
for L in [0, 13, 4, 2, 1]:
    t0 = time.time(); qm = QModel(L)
    r = BS.evaluate(qm, ev256, None, passages, tasks)
    r["loss1k"] = BS.evaluate(qm, ev1k, None)["loss"]
    res[L] = r
    name = {0: "q int (today)", 13: "q 27 levels", 4: "q two trits", 2: "q -2..2", 1: "q ternary"}[L]
    print(f"{name:14s} loss256 {r['loss']:.4f}  loss1k {r['loss1k']:.4f}  recite {r['recite']:.3f}  capitals {r['capitals']:.1f}  facts {r['facts']:.1f}   ({time.time()-t0:.0f}s)", flush=True)
json.dump({str(k): v for k, v in res.items()}, open(RUNS / "tritq.json", "w"), indent=1)
