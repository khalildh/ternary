"""Masked diffusion on multi-hop lookup (variable substitution): does a latent carried across denoising steps help,
and does InfiLoop (arXiv 2610.11570) beat carry-last for that carry? docs/infiloop.md section 3.

Sequence: shuffled assignments, then every name followed by its value digit (the only masked positions):
    dV;qX;0Z;5Y;...;xD;|Z0Y5K4L4...        K = e = t = 4: depth 3 (lookups needed); depths 1..maxd
Committed answers act as written-out working for deeper names. --onpolicy 1 trains by unrolling the sampler (Smin..S
steps, the model's own most confident predictions committed, a loss on the still-masked answers at every step);
--curr grows the training chains 1 -> maxd links. Between steps the model can carry a latent per position:
  plain    : nothing carried (each step sees only the tokens)
  carry    : h_t = z_t, the last step's final hidden state
  infiloop : h_t = N_t / D_t over z_1..z_t (N_0 = D_0 = 0), e_t = exp(clip(q . rms(z_t), -8, 8)), decay b learned
The carry enters the next step as emb(tokens) + W rms(h), W zero-initialized. Inference: K steps from all masked,
each unmasking the most confident masked positions; accuracy by depth. PyTorch on CPU:
    python loops/diffhops.py --mode infiloop --onpolicy 1 --Smin 1 --S 8 --B 32 --steps 4000 --curr 0.6 \\
        --eval_every 500 --evalK 1,2,4,8,12,16,24 --out run.json
"""
import argparse, json, math, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--mode", default="plain", choices=["plain", "carry", "infiloop"])
p.add_argument("--nv", type=int, default=12)
p.add_argument("--maxd", type=int, default=8)
p.add_argument("--curr", type=float, default=0)   # >0: training chains grow 1 -> maxd links over this fraction of training
p.add_argument("--layers", type=int, default=4)
p.add_argument("--d", type=int, default=128)
p.add_argument("--heads", type=int, default=4)
p.add_argument("--S", type=int, default=4)
p.add_argument("--Smin", type=int, default=0)       # >0: on-policy unroll length drawn from Smin..S each step          # unrolled denoising steps per training example
p.add_argument("--B", type=int, default=64)
p.add_argument("--steps", type=int, default=4000)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--ternary", type=int, default=1)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--evalK", default="1,2,4,8,13,26")
p.add_argument("--neval", type=int, default=2000)
p.add_argument("--onpolicy", type=int, default=0)   # 1: train by unrolling the sampler (own predictions committed)
p.add_argument("--eval_every", type=int, default=0)  # >0: quick exact accuracy (500 problems, K = S) every N steps
p.add_argument("--ckpt_every", type=int, default=0)     # save OUT.stepN.pt every N steps (0: never)
p.add_argument("--load", default="")   # a saved state dict; with --steps 0, evaluate it only
p.add_argument("--out", required=True)
a = p.parse_args()
torch.manual_seed(a.seed)

nv, maxd = a.nv, a.maxd
LET = "abcdefghijklmnopqrstuvwxyz"
MASK, V = 127, 128
P = 3 * nv + 1                    # assignments "vN;" and '|'
TT = nv                           # target: each queried name's value digit, right after the name
L = P + 2 * nv
ANS = P + 1 + 2 * torch.arange(nv)  # positions of the answers

def problems(rng, m, cap=None):
    """Shuffled assignments "3K;kB;bX;" (a value, then the uppercase name; values are digits or lowercase names) in
    chains of 1..maxd links; then every name in random order and its value digit. Returns tokens and the depth
    (lookups needed) of each target."""
    seqs, deps = [], []
    for _ in range(m):
        names = list(rng.permutation(list(LET))[:nv]); lines, val, dep = [], {}, {}
        rest = names
        while rest:
            k = int(min(len(rest), rng.integers(1, (cap or maxd) + 1))); c, rest = rest[:k], rest[k:]
            d = str(rng.integers(10)); lines.append(d + c[0].upper() + ";")
            for i in range(1, k): lines.append(c[i - 1] + c[i].upper() + ";")
            for i, v in enumerate(c): val[v], dep[v] = d, i + 1
        rng.shuffle(lines); q = list(rng.permutation(names))
        text = "".join(lines) + "|" + "".join(v.upper() + val[v] for v in q)
        seqs.append([ord(ch) for ch in text]); deps.append([dep[v] for v in q])
    return torch.tensor(seqs), np.array(deps)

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
ANG = torch.outer(torch.arange(L).float(), fr); COS, SIN = ANG.cos(), ANG.sin()
def rope(x):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * COS - x2 * SIN, x1 * SIN + x2 * COS], -1).flatten(-2)

class Layer(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.h = h; s.n1, s.n2 = Norm(d), Norm(d)
        s.qkv, s.o = TLin(d, 3 * d, bias=False), TLin(d, d, bias=False)
        m = (8 * d // 3 + 63) // 64 * 64
        s.up, s.down = TLin(d, 2 * m, bias=False), TLin(m, d, bias=False)
    def forward(s, x):
        B, T, D = x.shape
        q, k, v = s.qkv(s.n1(x)).view(B, T, 3, s.h, D // s.h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(rope(q), rope(k), v)  # bidirectional
        x = x + s.o(o.transpose(1, 2).reshape(B, T, D))
        u, g = s.up(s.n2(x)).chunk(2, -1)
        return x + s.down(F.silu(g) * u)

class Model(nn.Module):
    def __init__(s):
        super().__init__(); d = a.d
        s.emb = nn.Embedding(V, d); nn.init.normal_(s.emb.weight, std=0.02)
        s.layers = nn.ModuleList([Layer(d, a.heads) for _ in range(a.layers)])
        s.nf = Norm(d); s.head = nn.Linear(d, V, bias=False)
        s.cw = nn.Linear(d, d, bias=False); nn.init.zeros_(s.cw.weight)  # the carried latent's way in
        s.q = nn.Parameter(torch.zeros(d)); s.blogit = nn.Parameter(torch.tensor(math.log(0.55 / 0.45)))
    def step(s, tok, h):
        x = s.emb(tok)
        if h is not None: x = x + s.cw(rms(h))
        for l in s.layers: x = l(x)
        return s.head(s.nf(x)), x
    def init_carry(s, B):
        return {"N": None, "D": None, "h": None, "gam": []}
    def update(s, c, z):
        if a.mode == "plain": return c
        if a.mode == "carry": c["h"] = z; return c
        b = torch.sigmoid(s.blogit)
        e = torch.exp((rms(z) @ s.q).clamp(-8, 8)).unsqueeze(-1)
        if c["N"] is None: c["N"], c["D"] = e * z, e; c["gam"].append(1.0)
        else:
            c["gam"].append((e / (b * c["D"] + e))[:, ANS].mean().item())
            c["N"], c["D"] = b * c["N"] + e * z, b * c["D"] + e
        c["h"] = c["N"] / c["D"]; return c

m = Model()
if a.load: m.load_state_dict(torch.load(a.load))
opt = torch.optim.AdamW(m.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
sched = lambda t: min(1, (t + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1, t / a.steps))))

def train_step_onpolicy(rng, cap=None):
    """The sampler itself, K = S steps from all masked: commit the most confident predictions (detached argmax),
    loss on the still-masked positions at every step, the carried latent differentiable throughout."""
    seq, _ = problems(rng, a.B, cap)
    tok = seq.clone(); tok[:, ANS] = MASK
    c = m.init_carry(a.B); loss = 0.0; tgt = seq[:, ANS]
    S = int(rng.integers(a.Smin, a.S + 1)) if a.Smin else a.S
    for t in range(S):
        logits, z = m.step(tok, c["h"]); c = m.update(c, z)
        lg = logits[:, ANS]; masked = tok[:, ANS] == MASK
        loss = loss + F.cross_entropy(lg[masked], tgt[masked])
        with torch.no_grad():
            conf, pred = lg.softmax(-1).max(-1)
            take = math.ceil(int(masked[0].sum()) / (S - t))
            idx = conf.masked_fill(~masked, -1).topk(take, 1).indices
            cur = tok[:, ANS].clone(); cur.scatter_(1, idx, pred.gather(1, idx)); tok = tok.clone(); tok[:, ANS] = cur
    return loss / S

def train_step(rng, cap=None):
    if a.onpolicy: return train_step_onpolicy(rng, cap)
    seq, _ = problems(rng, a.B, cap)
    order = torch.from_numpy(np.argsort(rng.random((a.B, TT)), 1))           # reveal order of target positions
    rank = torch.empty_like(order); rank.scatter_(1, order, torch.arange(TT).expand(a.B, TT))
    lv = np.sort(rng.random((a.B, a.S)), 1); lv[:, 0] = 0                       # revealed fraction at each step
    c = m.init_carry(a.B); loss = 0.0
    for t in range(a.S):
        k = torch.from_numpy(np.floor(lv[:, t] * TT).astype(np.int64)).unsqueeze(1)
        masked = rank >= k                                                       # (B, TT)
        tok = seq.clone(); t2 = tok[:, ANS]; t2[masked] = MASK; tok[:, ANS] = t2
        logits, z = m.step(tok, c["h"])
        tgt = seq[:, ANS]
        loss = loss + F.cross_entropy(logits[:, ANS][masked], tgt[masked])
        c = m.update(c, z)
    return loss / a.S

@torch.no_grad()
def sample(seq, K):
    B = seq.shape[0]
    tok = seq.clone(); tok[:, ANS] = MASK
    c = m.init_carry(B)
    for t in range(K):
        logits, z = m.step(tok, c["h"]); c = m.update(c, z)
        lg = logits[:, ANS]; conf, pred = lg.softmax(-1).max(-1)
        masked = tok[:, ANS] == MASK
        left = int(masked[0].sum()); take = math.ceil(left / (K - t))
        conf = conf.masked_fill(~masked, -1)
        idx = conf.topk(take, 1).indices
        cur = tok[:, ANS]; cur.scatter_(1, idx, pred.gather(1, idx)); tok[:, ANS] = cur
    return tok, c["gam"]

def evaluate(K):
    m.eval(); rng = np.random.default_rng(777)
    seq, dep = problems(rng, a.neval)
    out, gam = sample(seq, K)
    right = (out[:, ANS] == seq[:, ANS]).numpy()
    by = {d: float(right[dep == d].mean()) for d in range(1, maxd + 1) if (dep == d).any()}
    m.train()
    return {"exact": float(right.all(1).mean()), "sum": float(right.mean()), "by_chain": by, "gamma": gam}

rng = np.random.default_rng(a.seed); t0 = time.time()
for step in range(a.steps):
    for g in opt.param_groups: g["lr"] = a.lr * sched(step)
    cap = min(maxd, 1 + int(step / (a.curr * a.steps) * maxd)) if a.curr else None
    loss = train_step(rng, cap)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    if step % 500 == 0 or step == a.steps - 1: print(f"{a.mode} step {step} loss {loss.item():.4f} {time.time()-t0:.0f}s", flush=True)
    if a.ckpt_every and (step + 1) % a.ckpt_every == 0: torch.save(m.state_dict(), f"{a.out[:-5]}.step{step + 1}.pt")
    if a.eval_every and (step + 1) % a.eval_every == 0:
        nev = a.neval; a.neval = 500; r = evaluate(a.S); a.neval = nev
        print(f"{a.mode} step {step + 1} acc@K={a.S} exact {r['exact']:.3f} values {r['sum']:.3f} by_depth " + " ".join(f"{k}:{v:.2f}" for k, v in r["by_chain"].items()), flush=True)
res = {"args": vars(a), "params": sum(p.numel() for p in m.parameters()), "train_s": time.time() - t0, "eval": {}}
for K in [int(k) for k in a.evalK.split(",")]:
    r = evaluate(K); res["eval"][K] = r
    print(f"{a.mode} K={K} exact {r['exact']:.3f} values {r['sum']:.3f} by_depth " +
          " ".join(f"{k}:{v:.3f}" for k, v in r["by_chain"].items()), flush=True)
res["beta"] = torch.sigmoid(m.blogit).item()
json.dump(res, open(a.out, "w"), indent=1)
