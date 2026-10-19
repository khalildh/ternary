"""Sign vs sparsity in a ternary FFN: a tiny char-level transformer whose FFN weights take a given alphabet
(docs/research_q3_third_trit.md; the MLP counterpart is evo/sign_ablation.py).

2 layers, d 128, 4 heads, context 64, pre-RMSNorm, FFN d -> F -> d with ReLU^2 (BitNet b1.58's); embeddings,
attention and the head stay fp32, so only the FFN's alphabet changes. FFN weights: fp32 latents, straight-through,
W_eff = alpha * Q with alpha = mean |W| (BitNet's absmean scale) and Q from the alphabet:

  float        Q = W / alpha (no quantization)
  tern         BitNet b1.58: round(W / alpha) clipped to [-1, 1];  tern@d: sign(W) on the d largest |W| per tensor
  b01@d        1 on the d largest W                               (sparsity, no sign)
  b01c@d       b01@d minus each output row's mean                  (fixed per-channel offset: Bx - c_j sum(x))
  b01o@d       b01@d minus a learned per-output offset c_j (init d)
               (--offset-scale: b01c / b01o divided by 2d(1-d), so that their mean |W| equals tern's / pm1's)
  pm1          sign(W)                                            (sign, no sparsity)

Needs torch (not a repo dependency):
    uv run --no-project --with torch --with numpy python evo/sign_ablation_lm.py --text input.txt --alpha tern
"""

import argparse
import json
import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def parse_alpha(s):
    if "@" in s:
        a, d = s.split("@")
        return a, float(d)
    return s, None


def topk_mask(v, d):
    k = max(1, int(round(d * v.numel())))
    thr = torch.kthvalue(v.flatten(), v.numel() - k + 1).values
    return (v >= thr).to(v.dtype)


class QLinear(nn.Module):
    def __init__(self, din, dout, alpha, offset_scale=False):
        super().__init__()
        self.offset_scale = offset_scale
        self.w = nn.Parameter(torch.randn(dout, din) / math.sqrt(din))
        self.alpha, self.d = parse_alpha(alpha)
        self.off = nn.Parameter(torch.full((dout, 1), self.d)) if self.alpha == "b01o" else None

    def q(self):
        """The integer pattern (no scale, no offset)."""
        w, a, d = self.w, self.alpha, self.d
        if a == "tern":
            if d is None:
                return torch.clamp(torch.round(w / (w.abs().mean() + 1e-8)), -1, 1)
            return torch.sign(w) * topk_mask(w.abs(), d)
        if a in ("b01", "b01c", "b01o"):
            return topk_mask(w, d)
        if a == "pm1":
            return torch.where(w >= 0, 1.0, -1.0)
        return None

    def weight(self, Q=None):
        w = self.w
        if self.alpha == "float" and Q is None:
            return w
        s = w.abs().mean()
        Q = self.q() if Q is None else Q
        if self.alpha == "b01c":
            Q = Q - Q.mean(1, keepdim=True)
        ste = w / s + (Q - w / s).detach()   # straight-through: forward Q, gradient as if identity
        if self.alpha == "b01o":
            ste = ste - self.off
        if self.offset_scale and self.alpha in ("b01c", "b01o"):
            ste = ste / (2 * self.d * (1 - self.d))   # mean |B - d| = 2d(1-d): the same mean |W| as tern / pm1
        return s * ste

    def forward(self, x, Q=None):
        return x @ self.weight(Q).t()


class Block(nn.Module):
    def __init__(self, d, h, ff, alpha, offset_scale=False):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.up, self.down = QLinear(d, ff, alpha, offset_scale), QLinear(ff, d, alpha, offset_scale)
        self.h = h
        self.override = None   # (Q_up, Q_down) for knockouts

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, T, D))
        qu, qd = self.override or (None, None)
        return x + self.down(F.relu(self.up(self.n2(x), qu)).square(), qd)


class LM(nn.Module):
    def __init__(self, V, d, L, h, ff, T, alpha, offset_scale=False):
        super().__init__()
        self.emb, self.pos = nn.Embedding(V, d), nn.Parameter(torch.randn(T, d) * 0.02)
        self.blocks = nn.ModuleList(Block(d, h, ff, alpha, offset_scale) for _ in range(L))
        self.nf, self.head = nn.RMSNorm(d), nn.Linear(d, V, bias=False)

    def forward(self, idx):
        x = self.emb(idx) + self.pos[: idx.shape[1]]
        for b in self.blocks:
            x = b(x)
        return self.head(self.nf(x))


def sign_stats(Q):
    """Q (out, in) in {-1,0,1}: per output row / input column, the minor sign's share of the nonzeros."""
    Q = Q.numpy()
    out = dict(density=float((Q != 0).mean()), plus_share=float((Q > 0).sum() / max((Q != 0).sum(), 1)))
    for name, ax in (("row", 1), ("col", 0)):
        p, m = (Q > 0).sum(ax), (Q < 0).sum(ax)
        nz = p + m
        ok = nz >= 10
        sh = np.minimum(p, m)[ok] / nz[ok]
        out[name] = dict(n=int(ok.sum()), minor_median=float(np.median(sh)), one_sided=float((sh < 0.05).mean()),
                         minor_p10=float(np.percentile(sh, 10)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", required=True)
    ap.add_argument("--alpha", default="tern")
    ap.add_argument("--ff", type=int, default=512)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=64)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--offset-scale", action="store_true",
                    help="b01c / b01o: divide by 2d(1-d), so the offset alphabet has the mean |W| of tern / pm1")
    ap.add_argument("--out")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    raw = open(a.text, encoding="utf-8").read()
    chars = sorted(set(raw))
    data = torch.tensor([chars.index(c) for c in raw], dtype=torch.long)
    n = int(0.9 * len(data))
    tr, va = data[:n], data[n:]
    g = torch.Generator().manual_seed(1234)
    vstarts = torch.randint(0, len(va) - a.ctx - 1, (200 * 16,), generator=g)   # fixed val windows

    def batch(src, starts):
        x = torch.stack([src[s:s + a.ctx] for s in starts])
        y = torch.stack([src[s + 1:s + a.ctx + 1] for s in starts])
        return x, y

    m = LM(len(chars), a.d, a.layers, 4, a.ff, a.ctx, a.alpha, a.offset_scale)
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.95))
    rg = torch.Generator().manual_seed(a.seed)
    t0 = time.time()
    for k in range(a.steps):
        lr = a.lr * min(1, (k + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * k / a.steps)))
        for gr in opt.param_groups:
            gr["lr"] = lr
        x, y = batch(tr, torch.randint(0, len(tr) - a.ctx - 1, (a.batch,), generator=rg))
        loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()

    @torch.no_grad()
    def val():
        tot = 0.0
        for i in range(0, len(vstarts), 400):
            x, y = batch(va, vstarts[i:i + 400])
            tot += F.cross_entropy(m(x).flatten(0, 1), y.flatten(), reduction="sum").item()
        return tot / (len(vstarts) * a.ctx)

    m.eval()
    res = dict(alpha=a.alpha + ("/os" if a.offset_scale else ""), ff=a.ff, seed=a.seed, steps=a.steps, val=val(), seconds=round(time.time() - t0, 1))
    alpha, d = parse_alpha(a.alpha)
    with torch.no_grad():
        if alpha != "float":
            res["density"] = [float((b.up.q() != 0).float().mean()) for b in m.blocks]
        if alpha == "tern":
            res["sign"] = {f"L{i}.{nm}": sign_stats(getattr(b, nm).q()) for i, b in enumerate(m.blocks)
                           for nm in ("up", "down")}
            # knockouts on the trained ternary FFN (val loss), as evo/sign_ablation.py's
            gen = torch.Generator().manual_seed(99)

            def per_row(Q, minor):
                Q = Q.clone()
                for j in range(Q.shape[0]):
                    r = Q[j]
                    p, mi = (r > 0).nonzero().flatten(), (r < 0).nonzero().flatten()
                    if minor:
                        r[mi if len(mi) <= len(p) else p] = 0
                    else:
                        nz = (r != 0).nonzero().flatten()
                        r[nz[torch.randperm(len(nz), generator=gen)[:min(len(p), len(mi))]]] = 0
                return Q

            kn = {"base": res["val"]}
            for name, fn in (("drop_minor", lambda Q: per_row(Q, True)), ("drop_rand", lambda Q: per_row(Q, False)),
                             ("neg_to_0", lambda Q: Q.clamp(min=0)),
                             ("neg_to_0c", lambda Q: Q.clamp(min=0) - Q.clamp(min=0).mean(1, keepdim=True))):
                for b in m.blocks:
                    b.override = (fn(b.up.q()), fn(b.down.q()))
                kn[name] = val()
                for b in m.blocks:
                    b.override = None
            res["knock"] = kn
    line = json.dumps(res)
    print(line, flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
