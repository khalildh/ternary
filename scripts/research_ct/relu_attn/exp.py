"""Softmax-free integer attention variants on the integer hybrid spec (tern/intref_hybrid.py), monkeypatched; scratch only.
variants: base (softmax), relu_t (ReLU(S)/T, no row stats), relu_z (ReLU(S)/sum ReLU, one end-of-row division),
topk (top-k ReLU: (S_j - S_(k+1))+ / T on the k best keys, streaming top-(k+1))."""
import sys, time, json, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[3]))
from tern import intref_hybrid as IH
from tern import intref_bwd as B
variant, seed, steps = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
T = int(sys.argv[4]) if len(sys.argv) > 4 else 32
V, D, NL, H, F, KVQ, Bb = 64, 64, 2, 2, 8, 1, 8
cfg = IH.Cfg(V, D, NL, H, F, KVQ, Bb, T)
rng = np.random.default_rng(seed)
succ = np.random.default_rng(1000).integers(0, V, (V, 4))
def window(r):
    h = [r.integers(V)]
    for _ in range(T // 2):
        h.append(succ[h[-1], r.integers(4)])
    w = h[:T // 2 + 1] + h[1:T // 2 + 1]
    return np.array(w[:T + 1])
def batch(r):
    ws = np.stack([window(r) for _ in range(Bb)])
    return ws[:, :-1].reshape(-1), ws[:, 1:].reshape(-1)
parts = [rng.normal(0, 0.05, V * D)]
for _ in range(NL):
    parts += [1 + rng.normal(0, 0.1, D), rng.normal(0, 0.05, 3 * D * D), rng.normal(0, 0.02, D * D),
              1 + rng.normal(0, 0.1, D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.02, F * F * D)]
parts.append(1 + rng.normal(0, 0.1, D))
par = IH.from_float(cfg, np.concatenate(parts).astype(np.float32))
tr = IH.Trainer(cfg, par, seed=seed, steps=steps, warmup=max(1, steps // 20))

I64, rshr, mm, heads, unheads, isq, satc, clampc = IH.I64, IH.rshr, IH.mm, IH.heads, IH.unheads, IH.isq, IH.satc, IH.clampc
LG = max(1, (T - 1).bit_length())        # ceil log2 T
K = 4
NEG = np.iinfo(I64).min // 4

def scores(q, k, c):
    qh, kh = heads(q, c), heads(k, c)
    S = rshr(mm(qh, kh.transpose(0, 1, 3, 2)) * isq(c.DH), 23)      # Q16
    mask = IH.attn_mask(c)
    return qh, kh, np.where(mask, S, NEG), mask

def weights(S, mask):
    """Q15 weights p and the per-key gradient scale: dS = (dP - rd) * g >> gs, g per key (0 off the support)."""
    r = np.maximum(S, 0)
    if variant == "relu_t":                   # p = s / T
        return rshr(r, 1 + LG), None
    if variant == "relu_z":                   # p = ReLU(S) / sum ReLU(S)
        Z = r.sum(axis=-1, keepdims=True)
        Zs = np.maximum(Z, 1)
        return np.where(Z > 0, ((r << 15) + (Zs >> 1)) // Zs, 0), Zs
    if variant == "topk":                     # p = (s_j - s_(k+1))+ / T on the top-k keys
        n = S.shape[-1]
        srt = -np.sort(-S, axis=-1)           # descending
        tau = srt[..., K:K + 1] if n > K else np.full(S.shape[:-1] + (1,), NEG, I64)
        tau = np.maximum(tau, 0)              # keys below 0 (or masked) never count: tau >= 0
        return rshr(np.maximum(S - tau, 0), 1 + LG), tau
    raise ValueError(variant)

def attend_v(q, k, v, c):
    qh, kh, S, mask = scores(q, k, c)
    p, _ = weights(S, mask)
    return clampc(unheads(rshr(mm(p, heads(v, c)), 11), c), IH.I32MAX)

def attn_bwd_v(q, k, v, dO, c):
    qh, kh, S, mask = scores(q, k, c)
    vh, dh = heads(v, c), heads(dO, c)
    p, aux = weights(S, mask)
    dV = satc(rshr(mm(p.transpose(0, 1, 3, 2), dh), 15))
    dP = satc(np.where(mask, rshr(mm(dh, vh.transpose(0, 1, 3, 2)), 12), 0))
    if variant == "relu_t":
        dS = rshr(np.where(S > 0, dP, 0), LG)
    elif variant == "relu_z":
        rd = rshr((p * dP).sum(axis=-1, keepdims=True), 15)
        dS = np.where(S > 0, ((dP - rd) << 16) // aux, 0)
    elif variant == "topk":
        tau = aux
        on = S > tau
        dS = rshr(np.where(on, dP, 0), LG)
        # the (k+1)-th key (tau's source, when tau came from a key and not the 0 floor) gets -sum of the top-k's dP
        at = (S == tau) & ~on & (tau > 0)
        first = np.cumsum(at, axis=-1) == 1
        at = at & first
        dS = dS - np.where(at, rshr(np.where(on, dP, 0).sum(axis=-1, keepdims=True), LG), 0)
    dS = rshr(dS * isq(c.DH), 15)
    dQ = satc(rshr(mm(dS, kh), 12))
    dK = satc(IH.colsum_dk(dS, qh))
    return unheads(dQ, c), unheads(dK, c), unheads(dV, c)

if variant != "base":
    IH.attend, IH.attn_bwd = attend_v, attn_bwd_v

r_eval = np.random.default_rng(999)
ev = [batch(r_eval) for _ in range(8)]
def evaluate():
    ls = np.stack([np.asarray(tr.forward(t, g)["loss"], np.float64).reshape(Bb, T) for t, g in ev]) / 65536
    return float(ls.mean()), float(ls[:, :, :T // 2].mean()), float(ls[:, :, T // 2:].mean())
log = []
t0 = time.time()
for s in range(steps):
    tok, tgt = batch(rng)
    i = tr.step(tok, tgt)
    if (s + 1) % (steps // 4) == 0:
        log.append((s + 1, *evaluate()))
print(json.dumps({"variant": variant, "seed": seed, "T": T, "log": log, "sec": time.time() - t0, "sat": int(i["sat"])}))
