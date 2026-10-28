"""Attention residuals (Kimi Team, arXiv 2603.15031; Nestor, arXiv 2610.31818 eq. 12) in a float proxy of the hybrid.

The model is triadic/train_memory.py's hybrid (attention with ternary keys / values, straight-through; triadic FFNs
out = sqrt(D) (l2(Wx h) (x) l2(Wy h)) C; tied embedding), the float model the integer trainer reproduces. Only the
residual connections change:

  plain   x = x + attn(norm(x)); x = x + ffn(norm(x))                        (the hybrid as it is)
  full    every sublayer reads h = norm(AttnRes(e, o_1, ..., o_{k-1})) over the embedding and every earlier
          sublayer output o_i; the head reads AttnRes over all of them (Kimi's Full AttnRes)
  block   blocks of M layers: within a block the sublayer outputs sum into a partial b; every sublayer reads
          h = norm(AttnRes(e, b_1, ..., b_{n-1}, b)) (b omitted while it is 0), the head AttnRes(e, b_1, ..., b_n)
          (Kimi's Block AttnRes as Nestor uses it, Appendix B eq. 13-17 with one column)

  AttnRes(z_1..z_N) = sum_i softmax_i(<q, z_i> / (sqrt(D) rms(z_i))) g_i z_i / rms(z_i)

with a learned query q (zero-initialized: a uniform mixture at the start) and learned per-source gains g (one at the
start), one (q, g) per use. docs/attnres.md. PyTorch on CPU:

    python attnres/lm.py --mode block --M 2 --data DIR --out res.json      # DIR: train.bin / valid.bin (uint16)
"""
import argparse, json, math, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--mode", default="plain", choices=["plain", "full", "block"])
p.add_argument("--M", type=int, default=2)             # block: layers per block
p.add_argument("--layers", type=int, default=6)
p.add_argument("--d", type=int, default=128)
p.add_argument("--heads", type=int, default=4)
p.add_argument("--F", type=int, default=24)            # triadic FFN code width (F^2 pairs)
p.add_argument("--V", type=int, default=8192)
p.add_argument("--T", type=int, default=256)
p.add_argument("--B", type=int, default=16)
p.add_argument("--steps", type=int, default=2000)
p.add_argument("--warmup", type=int, default=100)
p.add_argument("--lr", type=float, default=2e-3)
p.add_argument("--wd", type=float, default=0.1)
p.add_argument("--kv", type=int, default=1)            # ternary keys / values (straight-through)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--eval_every", type=int, default=250)
p.add_argument("--eval_windows", type=int, default=128)
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
a = p.parse_args()
torch.manual_seed(a.seed)
torch.set_num_threads(max(1, torch.get_num_threads()))

train = np.memmap(f"{a.data}/train.bin", dtype=np.uint16, mode="r")
valid = np.memmap(f"{a.data}/valid.bin", dtype=np.uint16, mode="r")
drng = np.random.default_rng(1000 + a.seed)                       # the data order: by seed, the same for every mode
vstarts = np.random.default_rng(123).integers(0, len(valid) - a.T - 1, size=a.eval_windows)


def windows(src, starts):
    w = torch.from_numpy(np.stack([src[s:s + a.T + 1] for s in starts]).astype(np.int64))
    return w[:, :-1], w[:, 1:]


def rms(x):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)


def l2(x):
    return x * torch.rsqrt(x.pow(2).sum(-1, keepdim=True) + 1e-6)


def tern(z):                                    # quantize_vec(z, 2): absmean ternary per vector, straight-through
    s = z.abs().mean(-1, keepdim=True) + 1e-12
    return z + ((z / s).round().clamp(-1, 1) * s - z).detach()


class Norm(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.g = nn.Parameter(torch.ones(d))

    def forward(s, x):
        return rms(x) * s.g


class AttnRes(nn.Module):
    """softmax over N sources by a learned query, of the unit-RMS sources times learned gains."""
    def __init__(s, d, n):
        super().__init__()
        s.q = nn.Parameter(torch.zeros(d))
        s.g = nn.Parameter(torch.ones(n))

    def forward(s, zs):
        u = torch.stack([rms(z) for z in zs], -2)                  # (B, T, N, D)
        w = torch.softmax((u @ s.q) / math.sqrt(u.shape[-1]), -1)  # (B, T, N)
        return ((w * s.g[:len(zs)]).unsqueeze(-1) * u).sum(-2)


def rope(x, pos):                               # x (B, H, T, dh)
    dh = x.shape[-1]
    inv = 10000 ** (-torch.arange(0, dh, 2, dtype=torch.float32) / dh)
    ang = pos[:, None] * inv[None]
    c, s_ = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s_, x1 * s_ + x2 * c], -1).flatten(-2)


class Attn(nn.Module):
    def __init__(s, d, h, out_std):
        super().__init__()
        s.h = h
        s.qkv = nn.Linear(d, 3 * d, bias=False)
        s.o = nn.Linear(d, d, bias=False)
        nn.init.normal_(s.o.weight, std=out_std)

    def forward(s, x, pos):
        B, T, D = x.shape
        q, k, v = (t.view(B, T, s.h, -1).transpose(1, 2) for t in s.qkv(x).chunk(3, -1))
        q, k = rope(q, pos), rope(k, pos)
        if a.kv:
            k, v = tern(k), tern(v)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return s.o(o.transpose(1, 2).reshape(B, T, D))


class TriFFN(nn.Module):
    def __init__(s, d, f, out_std):
        super().__init__()
        s.x, s.y = nn.Linear(d, f, bias=False), nn.Linear(d, f, bias=False)
        s.C = nn.Parameter(torch.randn(f * f, d) * out_std)

    def forward(s, h):
        x, y = l2(s.x(h)), l2(s.y(h))
        xy = (x[..., :, None] * y[..., None, :]).flatten(-2)
        return math.sqrt(h.shape[-1]) * (xy @ s.C)


class LM(nn.Module):
    def __init__(s):
        super().__init__()
        d, L = a.d, a.layers
        out_std = 0.02 / math.sqrt(2 * L)
        s.E = nn.Parameter(torch.randn(a.V, d) * 0.02)
        s.norms = nn.ModuleList(Norm(d) for _ in range(2 * L))
        s.subs = nn.ModuleList(m for _ in range(L) for m in (Attn(d, a.heads, out_std), TriFFN(d, a.F, out_std)))
        s.fnorm = Norm(d)
        if a.mode == "full":           # sublayer k reads e, o_1..o_k (k + 1 sources); the head 2L + 1
            s.res = nn.ModuleList(AttnRes(d, k + 1) for k in range(2 * L + 1))
        elif a.mode == "block":        # at most 1 + (blocks before) + 1 sources; the head 1 + blocks
            nb = -(-L // a.M)
            s.res = nn.ModuleList(AttnRes(d, 2 + (k // 2) // a.M) for k in range(2 * L))
            s.res.append(AttnRes(d, 1 + nb))

    def forward(s, tok):
        pos = torch.arange(tok.shape[1], dtype=torch.float32)
        e = s.E[tok]
        sub = lambda k, h: s.subs[k](h, pos) if k % 2 == 0 else s.subs[k](h)   # noqa: E731
        n = len(s.subs)
        if a.mode == "plain":
            x = e
            for k in range(n):
                x = x + sub(k, s.norms[k](x))
        elif a.mode == "full":
            src = [e]
            for k in range(n):
                src.append(sub(k, s.norms[k](s.res[k](src))))
            x = s.res[n](src)
        else:
            blocks, part = [e], None
            for k in range(n):
                o = sub(k, s.norms[k](s.res[k](blocks + ([part] if part is not None else []))))
                part = o if part is None else part + o
                if (k // 2) % a.M == a.M - 1 and k % 2 == 1 or k == n - 1:
                    blocks.append(part)
                    part = None
            x = s.res[n](blocks)
        return s.fnorm(x) @ s.E.T


m = LM()
nparam = sum(t.numel() for t in m.parameters())
mats = [t for n, t in m.named_parameters() if t.dim() == 2]
rest = [t for n, t in m.named_parameters() if t.dim() < 2]
opt = torch.optim.AdamW([{"params": mats, "weight_decay": a.wd}, {"params": rest, "weight_decay": 0.0}],
                        lr=a.lr, betas=(0.9, 0.95))
sched = lambda t: (t + 1) / a.warmup if t < a.warmup else \
    0.1 + 0.45 * (1 + math.cos(math.pi * (t - a.warmup) / max(1, a.steps - a.warmup)))   # noqa: E731
lrs = torch.optim.lr_scheduler.LambdaLR(opt, sched)


@torch.no_grad()
def evaluate():
    m.eval()
    tot = 0.0
    for i in range(0, a.eval_windows, a.B):
        x, y = windows(valid, vstarts[i:i + a.B])
        tot += F.cross_entropy(m(x).flatten(0, 1), y.flatten(), reduction="sum").item()
    m.train()
    return tot / (a.eval_windows * a.T)


log = dict(args=vars(a), params=nparam, evals=[], train=[])
t0 = time.time()
ema = None
for step in range(a.steps):
    x, y = windows(train, drng.integers(0, len(train) - a.T - 1, size=a.B))
    loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    lrs.step()
    ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
    if (step + 1) % 50 == 0:
        log["train"].append((step + 1, round(ema, 4)))
    if (step + 1) % a.eval_every == 0 or step + 1 == a.steps:
        v = evaluate()
        log["evals"].append((step + 1, round(v, 4)))
        print(f"{a.mode} step {step + 1} train {ema:.4f} val {v:.4f} {time.time() - t0:.0f}s", flush=True)
log["val"] = log["evals"][-1][1]
log["seconds"] = round(time.time() - t0)
if a.mode != "plain":           # what the mixtures learned: per use, the softmax weights over the sources at a probe
    with torch.no_grad():
        log["gains"] = [r.g.tolist() for r in m.res]
        log["q_norm"] = [round(r.q.norm().item(), 3) for r in m.res]
json.dump(log, open(a.out, "w"), indent=1)
