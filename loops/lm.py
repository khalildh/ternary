"""Looped vs unlooped byte LMs with ternary (BitNet-style, STE) weights; carry-last vs InfiLoop between loops.

Shape: prelude (P layers) -> core (C layers, shared) x R -> coda (P layers) -> tied head.
  carry:    h_t = z_t,  z_t = core(h_{t-1})
  infiloop: h_t = N_t / D_t, N_t = b N_{t-1} + e_t z_t, D_t = b D_{t-1} + e_t, e_t = exp(clip(q . rms(z_t), -8, 8))
            (arXiv 2610.11570, eq. 3-4), z_0 = h_0 = prelude output, b = sigmoid(logit) learned from 0.55.
  plain:    L distinct layers, no loop.
docs/infiloop.md. Byte-level, on the offline corpus of bytelevel/local_corpus.py; PyTorch on CPU:
    python loops/lm.py --mode infiloop --Rmin 1 --R 6 --corpus corpus.txt --out res.json
"""
import argparse, json, math, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--mode", default="infiloop", choices=["plain", "carry", "infiloop"])
p.add_argument("--layers", type=int, default=4)        # plain: layer count
p.add_argument("--pre", type=int, default=1)           # looped: prelude = coda layers
p.add_argument("--core", type=int, default=2)
p.add_argument("--R", type=int, default=3)             # training loop count
p.add_argument("--Rmin", type=int, default=0)          # >0: sample R uniformly in [Rmin, R] per step
p.add_argument("--d", type=int, default=128)
p.add_argument("--heads", type=int, default=4)
p.add_argument("--T", type=int, default=128)
p.add_argument("--B", type=int, default=32)
p.add_argument("--steps", type=int, default=3000)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--ternary", type=int, default=1)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--evalR", default="1,2,3,4,6,8,12,16,24,32")
p.add_argument("--corpus", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
torch.manual_seed(a.seed); np.random.seed(a.seed)

data = np.frombuffer(open(a.corpus, "rb").read(), dtype=np.uint8)
n = len(data); split = int(n * 0.95)
train, val = data[:split], data[split:]
vrng = np.random.default_rng(123)
vidx = vrng.integers(0, len(val) - a.T - 1, size=(48, a.B))

def batch(src, idx):
    x = np.stack([src[i:i + a.T] for i in idx]); y = np.stack([src[i + 1:i + a.T + 1] for i in idx])
    return torch.from_numpy(x.astype(np.int64)), torch.from_numpy(y.astype(np.int64))

class TLin(nn.Linear):
    def forward(self, x):
        w = self.weight
        if a.ternary:
            s = w.abs().mean().clamp(min=1e-5)
            wq = (w / s).round().clamp(-1, 1) * s
            w = w + (wq - w).detach()
        return F.linear(x, w)

def rms(x): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)

class Norm(nn.Module):
    def __init__(s, d): super().__init__(); s.g = nn.Parameter(torch.ones(d))
    def forward(s, x): return rms(x) * s.g

def rope(T, dh):
    f = 1.0 / (10000 ** (torch.arange(0, dh, 2).float() / dh))
    ang = torch.outer(torch.arange(T).float(), f)
    return ang.cos(), ang.sin()

COS, SIN = rope(a.T, a.d // a.heads)
def apply_rope(x):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * COS - x2 * SIN, x1 * SIN + x2 * COS], -1).flatten(-2)

class Layer(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h
        s.n1, s.n2 = Norm(d), Norm(d)
        s.qkv, s.o = TLin(d, 3 * d, bias=False), TLin(d, d, bias=False)
        m = (8 * d // 3 + 63) // 64 * 64
        s.up, s.down = TLin(d, 2 * m, bias=False), TLin(m, d, bias=False)
    def forward(s, x):
        B, T, D = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(apply_rope(q), apply_rope(k), v, is_causal=True)
        x = x + s.o(o.transpose(1, 2).reshape(B, T, D))
        u, g = s.up(s.n2(x)).chunk(2, -1)
        return x + s.down(F.silu(g) * u)

class Model(nn.Module):
    def __init__(s):
        super().__init__()
        d = a.d
        s.emb = nn.Embedding(256, d); nn.init.normal_(s.emb.weight, std=0.02)
        mk = lambda k: nn.ModuleList([Layer(d, a.heads) for _ in range(k)])
        if a.mode == "plain":
            s.pre, s.core, s.post = mk(a.layers), mk(0), mk(0)
        else:
            s.pre, s.core, s.post = mk(a.pre), mk(a.core), mk(a.pre)
        s.nf = Norm(d)
        if a.mode == "infiloop":
            s.q = nn.Parameter(torch.zeros(d))
            s.blogit = nn.Parameter(torch.tensor(math.log(0.55 / 0.45)))
        s.trace = None
    def core_step(s, h):
        for l in s.core: h = l(h)
        return h
    def forward(s, x, R):
        h = s.emb(x)
        for l in s.pre: h = l(h)
        if a.mode == "carry":
            for _ in range(R): h = s.core_step(h)
        elif a.mode == "infiloop":
            b = torch.sigmoid(s.blogit)
            def ew(z): return torch.exp((rms(z) @ s.q).clamp(-8, 8)).unsqueeze(-1)
            e0 = ew(h); N, Dn = e0 * h, e0
            gam = []
            for _ in range(R):
                z = s.core_step(h)
                e = ew(z)
                gam.append((e / (b * Dn + e)).mean().item())
                N, Dn = b * N + e * z, b * Dn + e
                h = N / Dn
            s.trace = gam
        for l in s.post: h = l(h)
        return s.nf(h) @ s.emb.weight.T

m = Model()
nparam = sum(p.numel() for p in m.parameters())
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
sched = lambda t: min(1, (t + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, t / a.steps))))

@torch.no_grad()
def evaluate(R):
    m.eval(); tot = 0.0
    for idx in vidx:
        x, y = batch(val, idx)
        tot += F.cross_entropy(m(x, R).flatten(0, 1), y.flatten()).item()
    m.train(); return tot / len(vidx)

rng = np.random.default_rng(a.seed); t0 = time.time(); log = []
for step in range(a.steps):
    for g in opt.param_groups: g["lr"] = a.lr * sched(step)
    R = int(rng.integers(a.Rmin, a.R + 1)) if a.Rmin else a.R
    x, y = batch(train, rng.integers(0, len(train) - a.T - 1, size=a.B))
    loss = F.cross_entropy(m(x, R).flatten(0, 1), y.flatten())
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    if step % 250 == 0 or step == a.steps - 1:
        print(f"{a.mode} step {step} loss {loss.item():.4f} {time.time()-t0:.0f}s", flush=True)

res = {"args": vars(a), "params": nparam, "train_s": time.time() - t0, "val": {}}
Rs = [1] if a.mode == "plain" else [int(r) for r in a.evalR.split(",")]
for R in Rs:
    res["val"][R] = evaluate(R)
    if a.mode == "infiloop": res.setdefault("gamma", {})[R] = m.trace
    print(f"{a.mode} R={R} val {res['val'][R]:.4f}", flush=True)
if a.mode == "infiloop": res["beta"] = torch.sigmoid(m.blogit).item()
json.dump(res, open(a.out, "w"), indent=1)
