"""A small float LM with the integer hybrid's triadic FFN, the model of the Overmann experiments
(docs/overmann_experiments.md). Not the integer hybrid: float32 weights, float attention; the FFN is
triadic/train_memory.py's TriadicFFN (codes x, y = l2-normalized projections, out = sqrt(D) (x ⊗ y) C, no
activation), so a fact written into one layer's cube C is the same kind of write as edit/'s.

    uv run --with torch python -m overmann.lm train runs/overmann/lm --minutes 90
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from overmann import books

CFG = dict(V=books.VOCAB, D=256, L=6, H=4, dk=32, T=512)


def rope(T, dh, base=10000.0):
    inv = 1.0 / base ** (torch.arange(0, dh, 2).float() / dh)
    f = torch.outer(torch.arange(T).float(), inv)
    return torch.cos(f), torch.sin(f)


def apply_rope(x, cos, sin):
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, D, H):
        super().__init__()
        self.H = H
        self.qkv, self.o = nn.Linear(D, 3 * D, bias=False), nn.Linear(D, D, bias=False)

    def forward(self, h, cos, sin):
        B, T, D = h.shape
        q, k, v = self.qkv(h).view(B, T, 3, self.H, D // self.H).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos[:T], sin[:T]), apply_rope(k, cos[:T], sin[:T])
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(y.transpose(1, 2).reshape(B, T, D))


class TriadicFFN(nn.Module):
    """out = sqrt(D) (x ⊗ y) C, x, y = l2norm of two projections (dk each); C: (dk^2, D)."""

    def __init__(self, D, dk):
        super().__init__()
        self.dk = dk
        self.x_proj, self.y_proj = nn.Linear(D, dk, bias=False), nn.Linear(D, dk, bias=False)
        self.C = nn.Parameter(torch.randn(dk * dk, D) * 0.02 / math.sqrt(dk))

    def code(self, h):
        """The pair code (.., dk^2): the key every position's cube read is addressed by."""
        x, y = F.normalize(self.x_proj(h), dim=-1), F.normalize(self.y_proj(h), dim=-1)
        return (x[..., :, None] * y[..., None, :]).flatten(-2)

    def forward(self, h, C=None):
        return math.sqrt(h.shape[-1]) * (self.code(h) @ (self.C if C is None else C))


class Block(nn.Module):
    def __init__(self, D, H, dk):
        super().__init__()
        self.n1, self.n2 = nn.RMSNorm(D), nn.RMSNorm(D)
        self.attn, self.ffn = Attention(D, H), TriadicFFN(D, dk)


class LM(nn.Module):
    def __init__(self, V, D, L, H, dk, T):
        super().__init__()
        self.cfg = dict(V=V, D=D, L=L, H=H, dk=dk, T=T)
        self.E = nn.Embedding(V, D)
        nn.init.normal_(self.E.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(D, H, dk) for _ in range(L))
        self.norm = nn.RMSNorm(D)
        cos, sin = rope(T, D // H)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, ids, cubes=None, taps=None):
        """Logits (B, T, V). cubes: {layer: C} replaces those layers' cubes (an edit); taps: a dict that receives
        taps[l] = the FFN's input (after its norm) at layer l and taps["pre", l] = the residual stream before the
        block."""
        h = self.E(ids)
        for l, b in enumerate(self.blocks):
            if taps is not None:
                taps["pre", l] = h
            h = h + b.attn(b.n1(h), self.cos, self.sin)
            u = b.n2(h)
            if taps is not None:
                taps[l] = u
            h = h + b.ffn(u, None if cubes is None else cubes.get(l))
        return self.norm(h) @ self.E.weight.T


def save(model, d, extra=None):
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), d / "model.pt")
    (d / "cfg.json").write_text(json.dumps({**model.cfg, **(extra or {})}, indent=1))


def load(d):
    d = Path(d)
    cfg = json.loads((d / "cfg.json").read_text())
    m = LM(**{k: cfg[k] for k in CFG})
    m.load_state_dict(torch.load(d / "model.pt"))
    return m.eval()


@torch.no_grad()
def logprobs(model, ids, window=None, stride=None):
    """(len(ids), V) float32 log-probs of the next token at every position of a 1-D sequence; past the model's window
    a sliding window (each position sees at most `window` tokens, at least window - stride)."""
    window = window or model.cfg["T"]
    stride = stride or window // 2
    ids = torch.as_tensor(np.asarray(ids), dtype=torch.long)
    n = len(ids)
    out = torch.empty(n, model.cfg["V"])
    s = 0                       # the next position to score
    while s < n:
        a = s - (window - stride) if s else 0     # its window starts window - stride tokens back
        b = min(n, a + window)
        lp = F.log_softmax(model(ids[a:b][None])[0].float(), -1)
        out[s:b] = lp[s - a:]
        s = b
    return out.numpy()


@torch.no_grad()
def eval_loss(model, ids, T, n=64, seed=0):
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, len(ids) - T - 1, n)
    tot = 0.0
    for s in starts:
        x = torch.as_tensor(ids[s:s + T + 1])
        tot += F.cross_entropy(model(x[None, :-1])[0], x[1:]).item()
    return tot / n


def train(out, minutes, B=8, lr=3e-3, warm=200, seed=0):
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    tr, va = books.load("train"), books.load("valid")
    model = LM(**CFG)
    T = CFG["T"]
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    rng = np.random.default_rng(seed)
    t0, step, log = time.time(), 0, []
    budget = minutes * 60
    ck = Path(out) / "resume.pt"
    if ck.exists():                     # a run stopped midway (a container restart) continues where it saved
        st = torch.load(ck, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        rng.bit_generator.state = st["rng"]
        step, log = st["step"], st["log"]
        t0 = time.time() - st["elapsed"]
        print(f"resumed at step {step}", flush=True)
    tps = None
    while True:
        el = time.time() - t0
        if el > budget:
            break
        frac = el / budget
        cur = lr * min(1.0, (step + 1) / warm) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = cur
        s = rng.integers(0, len(tr) - T - 1, B)
        x = torch.as_tensor(np.stack([tr[i:i + T + 1] for i in s]))
        loss = F.cross_entropy(model(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        if step % 200 == 0:
            tps = step * B * T / (time.time() - t0)
            vl = eval_loss(model.eval(), va, T, n=16)
            model.train()
            log.append(dict(step=step, tokens=step * B * T, train=loss.item(), valid=vl, lr=cur))
            Path(out).mkdir(parents=True, exist_ok=True)
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), rng=rng.bit_generator.state, step=step,
                            log=log, elapsed=time.time() - t0), ck)
            print(f"step {step} tokens {step * B * T:,} train {loss.item():.3f} valid {vl:.3f} "
                  f"({tps:,.0f} tok/s, {nparam / 1e6:.2f}M params)", flush=True)
    model.eval()
    vl = eval_loss(model, va, T, n=128)
    save(model, out, dict(steps=step, tokens=step * B * T, valid_loss=vl, minutes=minutes, params=nparam))
    Path(out, "log.json").write_text(json.dumps(log))
    print(f"done: {step} steps, {step * B * T:,} tokens, valid {vl:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train"])
    ap.add_argument("out")
    ap.add_argument("--minutes", type=float, default=90)
    a = ap.parse_args()
    train(a.out, a.minutes)
