"""Multi-hop variable chasing: do loops (from scratch, or retrofitted onto a trained plain model) buy reasoning depth?

docs/infiloop.md. Example: shuffled assignments (a value, then the uppercase name it is assigned to), then every
name queried; the answers are targets only (inputs show '.'), bucketed by hop depth:
    3K;kB;bX;...;?X.?K.?B.         X = b = k = 3: depths 3, 1, 2
Training chains have at most --train_hops links (--curr: the limit grows from 1); evaluation uses one chain of
--test_hops links among distractor chains.
Models: ternary (BitNet STE) weights, byte tokens, pre-norm SwiGLU, RoPE, causal.
  plain L                       : L distinct layers
  loop  pre / core x R / post   : carry (h_t = z_t) or infiloop (arXiv 2610.11570 eq. 3-4)
  retrofit FROM.pt              : plain checkpoint, layers [a, b) become the looped core; with --z0 0 (N_0 = D_0 = 0)
                                  R = 1 is the plain model exactly
PyTorch on CPU (MLX has no Linux CPU build in this environment):
    python loops/hops.py --mode plain --layers 8 --nvars 16 --train_hops 4 --test_hops 8 --B 64 --steps 4000 \\
        --curr 0.6 --save p8.pt --out p8.json
    python loops/hops.py --retrofit p8.pt --mode infiloop --z0 0 --core_at 3 --core 2 --Rmin 1 --R 4 --nvars 16 \\
        --train_hops 4 --test_hops 8 --B 64 --steps 1500 --lr 1e-3 --evalR 1,2,3,4,6,8 --out rf.json
"""
import argparse, json, math, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--mode", default="plain", choices=["plain", "carry", "infiloop"])
p.add_argument("--layers", type=int, default=8)
p.add_argument("--pre", type=int, default=1)
p.add_argument("--core", type=int, default=2)
p.add_argument("--post", type=int, default=1)
p.add_argument("--Rmin", type=int, default=1)
p.add_argument("--R", type=int, default=1)
p.add_argument("--z0", type=int, default=1)            # 1: z_0 in the aggregate (paper); 0: excluded (exact retrofit)
p.add_argument("--retrofit", default="")               # plain checkpoint to loop
p.add_argument("--core_at", type=int, default=3)       # retrofit: core = layers [core_at, core_at + core)
p.add_argument("--d", type=int, default=128)
p.add_argument("--heads", type=int, default=4)
p.add_argument("--B", type=int, default=128)
p.add_argument("--steps", type=int, default=4000)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--nvars", type=int, default=16)
p.add_argument("--train_hops", type=int, default=6)
p.add_argument("--test_hops", type=int, default=10)
p.add_argument("--evalR", default="1,2,3,4,6,8")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--ternary", type=int, default=1)
p.add_argument("--curr", type=float, default=0)    # >0: max chain length grows 1 -> train_hops over this fraction of training
p.add_argument("--save", default="")
p.add_argument("--out", required=True)
a = p.parse_args()
torch.manual_seed(a.seed)

LET = "abcdefghijklmnopqrstuvwxyz"
T = a.nvars * 6  # "vN;" * n + "?N" + answer, every name queried

def example(rng, first, maxh=None):
    """"3K;kB;bX;?X3?K3?B3": a value then the (uppercase) name it is assigned to; values are digits or lowercase
    names. Chains: one of length `first` (None: random like the rest, at most train_hops), the rest random. Every name
    is queried at the end in random order. Returns the text and [(index of the queried name, depth)]."""
    names = list(rng.permutation(list(LET))[:a.nvars])
    lines, val, dep = [], {}, {}
    def chain(c):
        d = str(rng.integers(10)); lines.append(d + c[0].upper() + ";")
        for i in range(1, len(c)): lines.append(c[i-1] + c[i].upper() + ";")
        for i, v in enumerate(c): val[v], dep[v] = d, i + 1
    rest = names
    if first: chain(rest[:first]); rest = rest[first:]
    while rest:
        k = int(min(len(rest), rng.integers(1, (maxh or a.train_hops) + 1)))
        chain(rest[:k]); rest = rest[k:]
    rng.shuffle(lines)
    text, qs = "".join(lines), []
    for v in rng.permutation(names):
        qs.append((len(text) + 1, dep[v])); text += "?" + v.upper() + val[v]
    return text, qs

def batch(rng, n, first=None, maxh=None):
    ex = [example(rng, first, maxh) for _ in range(n)]
    x = torch.tensor([[ord(c) for c in e] for e, _ in ex])
    mask = torch.zeros(n, T - 1, dtype=torch.long)  # 0: no target, else the depth
    xin = x[:, :-1].clone()
    for i, (_, qs) in enumerate(ex):
        for j, d in qs:
            mask[i, j] = d
            if j + 1 < T - 1: xin[i, j + 1] = ord(".")  # the answers are targets, never inputs
    return xin, x[:, 1:], mask

class TLin(nn.Linear):
    def forward(s, x):
        if not a.ternary: return F.linear(x, s.weight)
        w = s.weight; sc = w.abs().mean().clamp(min=1e-5)
        wq = (w / sc).round().clamp(-1, 1) * sc
        return F.linear(x, w + (wq - w).detach())

def rms(x): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
class Norm(nn.Module):
    def __init__(s, d): super().__init__(); s.g = nn.Parameter(torch.ones(d))
    def forward(s, x): return rms(x) * s.g
dh = a.d // a.heads
fr = 1.0 / (10000 ** (torch.arange(0, dh, 2).float() / dh))
ANG = torch.outer(torch.arange(T).float(), fr); COS, SIN = ANG.cos(), ANG.sin()
def rope(x):
    n = x.shape[-2]; c, s = COS[:n], SIN[:n]; x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)

class Layer(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h; s.n1, s.n2 = Norm(d), Norm(d)
        s.qkv, s.o = TLin(d, 3 * d, bias=False), TLin(d, d, bias=False)
        m = (8 * d // 3 + 63) // 64 * 64
        s.up, s.down = TLin(d, 2 * m, bias=False), TLin(m, d, bias=False)
    def forward(s, x):
        B, n, D = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, n, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True)
        x = x + s.o(o.transpose(1, 2).reshape(B, n, D))
        u, g = s.up(s.n2(x)).chunk(2, -1)
        return x + s.down(F.silu(g) * u)

class Model(nn.Module):
    def __init__(s, pre, core, post, mode):
        super().__init__(); d = a.d; s.mode = mode
        s.emb = nn.Embedding(128, d); nn.init.normal_(s.emb.weight, std=0.02)
        mk = lambda k: nn.ModuleList([Layer(d, a.heads) for _ in range(k)])
        s.pre, s.core, s.post = mk(pre), mk(core), mk(post)
        s.nf = Norm(d)
        s.q = nn.Parameter(torch.zeros(d)); s.blogit = nn.Parameter(torch.tensor(math.log(0.55 / 0.45)))
        s.gam = None
    def forward(s, x, R=1):
        h = s.emb(x)
        for l in s.pre: h = l(h)
        if s.mode == "infiloop" and len(s.core):
            b = torch.sigmoid(s.blogit)
            ew = lambda z: torch.exp((rms(z) @ s.q).clamp(-8, 8)).unsqueeze(-1)
            if a.z0: e0 = ew(h); N, Dn = e0 * h, e0
            else: N, Dn = torch.zeros_like(h), torch.zeros_like(h[..., :1])
            g = []
            for _ in range(R):
                z = h
                for l in s.core: z = l(z)
                e = ew(z); g.append((e / (b * Dn + e))[:, -1].mean().item())
                N, Dn = b * N + e * z, b * Dn + e; h = N / Dn
            s.gam = g
        else:
            for _ in range(R if len(s.core) else 0):
                for l in s.core: h = l(h)
        for l in s.post: h = l(h)
        return s.nf(h) @ s.emb.weight.T

if a.retrofit:
    src = torch.load(a.retrofit)
    L = sum(1 for k in src if k.startswith("pre.") and k.endswith(".n1.g"))
    c0, c1 = a.core_at, a.core_at + a.core
    m = Model(c0, a.core, L - c1, a.mode)
    sd = {}
    for k, v in src.items():
        if k.startswith("pre."):
            i, rest = int(k.split(".")[1]), k.split(".", 2)[2]
            if i < c0: sd[f"pre.{i}.{rest}"] = v
            elif i < c1: sd[f"core.{i-c0}.{rest}"] = v
            else: sd[f"post.{i-c1}.{rest}"] = v
        elif not k.startswith(("q", "blogit")): sd[k] = v
    missing = m.load_state_dict(sd, strict=False)
    print("retrofit", L, "layers, core", (c0, c1), missing, flush=True)
elif a.mode == "plain":
    m = Model(a.layers, 0, 0, "plain")
else:
    m = Model(a.pre, a.core, a.post, a.mode)

opt = torch.optim.AdamW(m.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
sched = lambda t: min(1, (t + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, t / max(1, a.steps)))))

@torch.no_grad()
def evaluate(R):
    m.eval(); rng = np.random.default_rng(999); acc = {}
    x, y, mask = batch(rng, 1000, a.test_hops)  # one chain of test_hops: queries at every depth up to it
    ok = m(x, R).argmax(-1) == y
    for h in range(1, a.test_hops + 1): acc[h] = ok[mask == h].float().mean().item()
    m.train(); return acc

rng = np.random.default_rng(a.seed); t0 = time.time()
res = {"args": vars(a), "params": sum(p.numel() for p in m.parameters())}
if a.retrofit: res["before"] = {R: evaluate(R) for R in [1, 2, 3]}
for step in range(a.steps):
    for g in opt.param_groups: g["lr"] = a.lr * sched(step)
    R = int(rng.integers(a.Rmin, a.R + 1))
    maxh = min(a.train_hops, 1 + int(step / (a.curr * a.steps) * a.train_hops)) if a.curr else None
    x, y, mask = batch(rng, a.B, maxh=maxh)
    loss = F.cross_entropy(m(x, R)[mask > 0], y[mask > 0])
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    if step % 500 == 0 or step == a.steps - 1: print(f"step {step} loss {loss.item():.4f} {time.time()-t0:.0f}s", flush=True)
if a.save: torch.save(m.state_dict(), a.save)
Rs = [1] if a.mode == "plain" and not a.retrofit else [int(r) for r in a.evalR.split(",")]
res["after"] = {}
for R in Rs:
    res["after"][R] = evaluate(R)
    if m.gam is not None and m.mode == "infiloop" and len(m.core): res.setdefault("gamma", {})[R] = m.gam
    print(f"R={R}", " ".join(f"{h}:{v:.3f}" for h, v in res["after"][R].items()), flush=True)
res["beta"] = torch.sigmoid(m.blogit).item(); res["train_s"] = time.time() - t0
json.dump(res, open(a.out, "w"), indent=1)
