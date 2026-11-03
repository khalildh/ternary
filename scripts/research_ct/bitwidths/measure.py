import sys, numpy as np, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))
import tern.intref_hybrid as IH
from tern.intref_hybrid import *

def bl(x):
    m = int(np.abs(np.asarray(x, np.int64)).max()) if np.size(x) else 0
    return m.bit_length()

REC = []
LAST = []
orig = IH.attn_bwd
def ternparts(k, cfg):
    # k^ = s t per head vector: s = gcd-ish; recover s as max|k^| per vector, t = k^/s
    kh = heads(k, cfg)
    s = np.abs(kh).max(axis=-1, keepdims=True)
    return kh, s
def rec_attn_bwd(q, k, v, dO, cfg):
    p = probs(q, k, cfg)
    qh, kh, vh, dh = heads(q, cfg), heads(k, cfg), heads(v, cfg), heads(dO, cfg)
    mask = attn_mask(cfg)
    dP = satc(np.where(mask, rshr(mm(dh, vh.transpose(0, 1, 3, 2)), 12), 0))
    rd = rshr((p * dP).sum(axis=-1, keepdims=True), 15)
    dS = rshr(p * (dP - rd), 15)
    dS = rshr(dS * isq(cfg.DH), 15)
    sk = np.abs(kh).max(axis=-1); sv = np.abs(vh).max(axis=-1)
    T = cfg.T
    # 32-slice max |A| * max |B| (log2) for each product
    def slices(A, Bm, axis_k):  # A (..., r, k) contracted over k with Bm (..., k, d)
        out = []
        for k0 in range(0, A.shape[-1], 32):
            a = np.abs(A[..., k0:k0+32]).max(); b = np.abs(Bm[..., k0:k0+32, :]).max()
            if a and b: out.append(np.log2(float(a) * float(b) * 32))
        return max(out) if out else 0
    Pv = p * sv[:, :, None, :]           # P s_j  (attn_v's A)
    dSs = dS * sk[:, :, None, :]         # dS' s_j (dQ with B = t)
    REC.append(dict(P=bl(p), q=bl(qh), k=bl(kh), v=bl(vh), dO=bl(dh), dP=bl(dP), dS=bl(dS), s_k=bl(sk), s_v=bl(sv),
        Ps=bl(Pv), dSs=bl(dSs),
        res_dQ=bl(mm(dS, kh)), res_dK=bl(mm(dS.transpose(0,1,3,2), qh)), res_dV=bl(mm(p.transpose(0,1,3,2), dh)),
        res_O=bl(mm(p, vh)),
        sl_dQ=slices(dS, kh, -1), sl_dK=slices(dS.transpose(0,1,3,2), qh, -1), sl_dV=slices(p.transpose(0,1,3,2), dh, -1),
        rowmass_dS=bl(np.abs(dS).sum(-1))))
    LAST.append((p, dS, qh, kh, vh, dh, sk, sv))
    return orig(q, k, v, dO, cfg)
IH.attn_bwd = rec_attn_bwd

V, D, NL, H, F, KVQ, B, T = 256, 192, 2, 2, 8, 1, 2, 256
cfg_t = (V, D, NL, H, F, KVQ, B, T)
rng = np.random.default_rng(0)
parts = [rng.normal(0, 0.05, V * D)]
for _ in range(NL):
    parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.05, 3 * D * D), rng.normal(0, 0.02, D * D),
              1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.02, F * F * D)]
parts.append(1 + rng.normal(0, 0.1, D))
cfg = IH.Cfg(*cfg_t)
par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 6
tr = IH.Trainer(cfg, par, seed=0, steps=steps, warmup=1, lr=int(float(sys.argv[2])*2**32) if len(sys.argv) > 2 else IH.LR)
# structured data: repeating pattern so attention learns something
base = rng.integers(0, V, size=64)
for s in range(steps):
    w = np.concatenate([np.tile(base, (B * T + 1) // 64 + 1)[:B*T+1]])
    w = np.where(rng.random(w.shape) < 0.1, rng.integers(0, V, w.shape), w)
    t0 = time.time()
    info = tr.step(w[:-1], w[1:])
    print("step", s, "loss", info["loss"], f"{time.time()-t0:.1f}s", flush=True)
keys = list(REC[0])
print("bitlen (max over layers) per step:")
print(" ".join(f"{k:>9}" for k in keys))
for i in range(0, len(REC), NL):
    print(" ".join(f"{max(r[k] for r in REC[i:i+NL]):9.1f}" for k in keys))

# per-tile dynamic analysis on the last step's tensors (recomputed in the wrapper: store them)

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
from passes import limb
import math
def bits(x): return int(x).bit_length()
def tiles(A, Bm, name, Lk=32, Rr=32):
    """A (bh, R, K), Bm (bh, K, d): per (bh, 32-row tile, 32-k slice): a = bitlen max|A|, b = bitlen max|B|."""
    st = {"n": 0, "zero": 0, "int32": 0, "p32": [], "pw": []}
    for z in range(A.shape[0]):
        for r0 in range(0, A.shape[1], Rr):
            for k0 in range(0, A.shape[2], Lk):
                a = bits(np.abs(A[z, r0:r0+Rr, k0:k0+Lk]).max()); b = bits(np.abs(Bm[z, k0:k0+Lk]).max())
                if a == 0 or b == 0: st["zero"] += 1; continue
                st["n"] += 1
                if (1 << a) * (1 << b) * Lk <= 2**31: st["int32"] += 1   # conservative (|x| < 2^bits)
                st["p32"].append(limb(a, b, 32)[0]); st["pw"].append((a, b))
    p = np.array(st["p32"]); ab = np.array(st["pw"])
    print(f"{name:20} slices {st['n']:6} (+{st['zero']} empty)  int32-safe {st['int32']/st['n']:.2f}  "
          f"limb passes L=32: mean {p.mean():.2f} max {p.max()}  A bits med/max {np.median(ab[:,0]):.0f}/{ab[:,0].max()}  B bits med/max {np.median(ab[:,1]):.0f}/{ab[:,1].max()}")
for li, (p, dS, qh, kh, vh, dh, sk, sv) in enumerate(LAST[-NL:]):
    print("layer", li)
    f = lambda x: x.reshape(-1, *x.shape[-2:])
    t_k = np.sign(kh); t_v = np.sign(vh)
    tiles(f(dS), f(kh), "dQ dS'.k^")
    tiles(f(dS * sk[:, :, None, :]), f(t_k), "dQ (dS's).t")
    tiles(f(dS.transpose(0,1,3,2)), f(qh), "dK dS'^T.q")
    tiles(f(p.transpose(0,1,3,2)), f(dh), "dV P^T.dO")
    tiles(f(p * sv[:, :, None, :]), f(t_v), "PV (Ps).t")
