"""Masked (absorbing-state) diffusion vs autoregression on the integer hybrid spec (tern/intref_hybrid.py), CPU only.

The same integer model, rule and windows; the diffusion model attends bidirectionally (cfg.causal = False), reads a
window with k of its T tokens replaced by MASK (k stratified over the batch: k_b = ceil((b + u) T / B)) and is trained
on the masked positions, each window's dlogits scaled by T / k (integers: rdiv), the any-order ELBO weighting. Its
validation number is that bound per token, E_k[mean CE over the k masked]; the AR number is the exact per-token loss.
Mode "mixed": one model, the steps alternating AR (causal, odd steps) and diffusion (bidirectional, even steps), the
attention mask switched per step; evaluated both ways. No shift: a real input token predicts the next one (AR), a MASK
input predicts its own position (diffusion), so the one head serves both.

Python, not tern: it drives the numpy reference trainer (the tern trainer has no non-causal attention yet).

    uv run python scripts/research_diffusion/masked_diffusion.py --steps 600 --out runs/diffusion
"""

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))  # the repo

from tern import intref_hybrid as IH  # noqa: E402
from ternary.paths import ROOT  # noqa: E402

I64 = np.int64
CHARS = "\n" + "".join(chr(c) for c in range(32, 127))   # 96 symbols; MASK = 96
MASK = len(CHARS)
V = MASK + 1


def corpus():
    """The repo's docs as one byte stream (non-ASCII dropped), ids 0..95; train / validation split 95 / 5."""
    files = sorted(glob.glob(str(ROOT / "docs" / "*.md"))) + sorted(glob.glob(str(ROOT / "*" / "README.md")))
    idx = {c: i for i, c in enumerate(CHARS)}
    ids = np.array([idx[c] for f in files for c in open(f, encoding="utf-8", errors="ignore").read() if c in idx], I64)
    cut = int(len(ids) * 0.95)
    return ids[:cut], ids[cut:]


def init_params(cfg, seed):
    """Float initialization in the float trainer's flat layout (as tests/test_hybrid_int.py), then quantized."""
    D, F, NL = cfg.D, cfg.F, cfg.NL
    rng = np.random.default_rng(seed)
    parts = [rng.normal(0, 0.05, cfg.V * D)]
    for _ in range(NL):
        parts += [np.ones(D), rng.normal(0, D ** -0.5, 3 * D * D), rng.normal(0, 0.02, D * D),
                  np.ones(D), rng.uniform(-D ** -0.5, D ** -0.5, 2 * F * D), rng.normal(0, 0.02, F * F * D)]
    parts.append(np.ones(D))
    return IH.from_float(cfg, np.concatenate(parts).astype(np.float32))


def mask_batch(w, rng, ks=None):
    """w (B, T) clean windows -> (tok, tgt, k): k_b positions of window b masked (stratified k unless given)."""
    Bn, T = w.shape
    if ks is None:
        u = rng.random()
        ks = np.minimum(T, np.ceil((np.arange(Bn) + u) * T / Bn).astype(I64).clip(1))
    tok, tgt = w.copy(), np.full_like(w, IH.IGNORE)
    for b, k in enumerate(ks):
        pos = rng.choice(T, size=int(k), replace=False)
        tok[b, pos] = MASK
        tgt[b, pos] = w[b, pos]
    return tok, tgt, np.asarray(ks, I64)


class DiffusionTrainer(IH.Trainer):
    """Trainer.step with each window's dlogits scaled by T / k (rounded integer division)."""

    def dstep(self, tok, tgt, ks):
        cfg = self.cfg
        self.t += 1
        IH.B.sat_count()
        IH.SAT["fwd"], IH.SAT_G["n"] = 0, 0
        f = self.forward(tok.reshape(-1), tgt.reshape(-1))
        k = np.repeat(ks, cfg.T)[:, None]
        dl = f["dlogits"] * cfg.T
        f["dlogits"] = np.where(dl >= 0, (dl + k // 2) // k, -((-dl + k // 2) // k))
        G = self.backward(f, tok.reshape(-1), self.t)
        info = self.update(G, self.t)
        info.update(loss=int(f["loss"].sum()), n=int((tgt >= 0).sum()), sat=IH.B.sat_count(), sat_fwd=IH.SAT["fwd"])
        return info


def windows(ids, starts, T):
    return np.stack([ids[s:s + T + 1] for s in starts])


def eval_ar(tr, val, nwin):
    cfg = tr.cfg
    tot = n = 0
    for i in range(0, nwin, cfg.B):
        w = windows(val, [(i + b) * cfg.T for b in range(cfg.B)], cfg.T)
        f = tr.forward(w[:, :-1].reshape(-1), w[:, 1:].reshape(-1))
        tot += int(f["loss"].sum())
        n += w[:, 1:].size
    return tot / 65536 / n


def eval_diff(tr, val, nwin, reps=4, seed=12345):
    """The per-token bound E_k[mean CE over the k masked], k stratified per batch, `reps` maskings per window."""
    cfg = tr.cfg
    rng = np.random.default_rng(seed)
    acc = []
    for _ in range(reps):
        for i in range(0, nwin, cfg.B):
            w = windows(val, [(i + b) * cfg.T for b in range(cfg.B)], cfg.T)[:, :cfg.T]
            tok, tgt, ks = mask_batch(w, rng)
            f = tr.forward(tok.reshape(-1), tgt.reshape(-1))
            per = f["loss"].reshape(cfg.B, cfg.T).sum(axis=1) / 65536
            acc += list(per / ks)
    return float(np.mean(acc))


def logits_np(tr, tok):
    f = tr.forward(tok.reshape(-1), np.full(tok.size, IH.IGNORE, I64))
    return f["logits"].reshape(tok.shape + (-1,)).astype(np.float64) / 65536


def sample(lg, rng, temp):
    lg = lg[..., :MASK] / temp
    p = np.exp(lg - lg.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return np.array([rng.choice(MASK, p=r) for r in p.reshape(-1, MASK)]).reshape(p.shape[:-1]), p


def gen_diff(tr, prompt, steps, rng, temp=0.7):
    """All T positions after the prompt start as MASK; each step unmasks the most confident masked positions."""
    cfg = tr.cfg
    tok = np.full((cfg.B, cfg.T), MASK, I64)
    tok[:, :len(prompt)] = prompt
    todo = cfg.T - len(prompt)
    for s in range(steps):
        masked = tok == MASK
        n = int(np.ceil(todo * (s + 1) / steps)) - int(np.ceil(todo * s / steps))
        x, p = sample(logits_np(tr, tok), rng, temp)
        conf = np.where(masked, p.max(-1), -1)
        for b in range(cfg.B):
            for j in np.argsort(-conf[b])[:n]:
                if masked[b, j]:
                    tok[b, j] = x[b, j]
    return tok


def gen_ar(tr, prompt, rng, temp=0.7):
    cfg = tr.cfg
    tok = np.zeros((cfg.B, cfg.T), I64)
    tok[:, :len(prompt)] = prompt
    for t in range(len(prompt), cfg.T):
        x, _ = sample(logits_np(tr, tok)[:, t - 1], rng, temp)
        tok[:, t] = x
    return tok


def text(row):
    return "".join(CHARS[i] if i < MASK else "_" for i in row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--ffn", type=int, default=12)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-windows", type=int, default=64)
    ap.add_argument("--modes", default="ar,diff")
    ap.add_argument("--out", default="runs/diffusion")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tr_ids, val = corpus()
    print(f"corpus: {len(tr_ids)} train / {len(val)} validation characters, V {V}")
    results = {}
    for mode in a.modes.split(","):
        cfg = IH.Cfg(V, a.dim, a.layers, a.heads, a.ffn, 1, a.batch, a.seq)
        cfg.causal = mode == "ar"
        cls = IH.Trainer if mode == "ar" else DiffusionTrainer
        tr = cls(cfg, init_params(cfg, a.seed), seed=a.seed, steps=a.steps, warmup=max(1, a.steps // 20))
        drng, rng = np.random.default_rng(a.seed + 1), np.random.default_rng(a.seed + 2)
        hist, t0 = [], time.time()
        for s in range(1, a.steps + 1):
            w = windows(tr_ids, drng.integers(0, len(tr_ids) - a.seq - 1, a.batch), a.seq)
            ar_step = mode == "ar" or (mode == "mixed" and s % 2 == 1)
            cfg.causal = ar_step
            if ar_step:
                info = tr.step(w[:, :-1].reshape(-1), w[:, 1:].reshape(-1))
            else:
                tok, tgt, ks = mask_batch(w[:, :-1], rng)
                info = tr.dstep(tok, tgt, ks)
            if s % a.eval_every == 0 or s == a.steps:
                vals = {}
                if mode in ("ar", "mixed"):
                    cfg.causal = True
                    vals["ar"] = eval_ar(tr, val, a.eval_windows)
                if mode in ("diff", "mixed"):
                    cfg.causal = False
                    vals["diff"] = eval_diff(tr, val, a.eval_windows)
                hist.append((s, vals))
                vs = " ".join(f"val_{k} {v:.4f} ({v / np.log(2):.3f} bits/char)" for k, v in vals.items())
                print(f"{mode} step {s} train {info['loss'] / 65536 / max(info['n'], 1):.3f} {vs} "
                      f"sat {info['sat']} {time.time() - t0:.0f}s", flush=True)
        grng = np.random.default_rng(7)
        prompt = np.array([CHARS.index(c) for c in "The model "], I64)
        samples = {}
        if mode in ("ar", "mixed"):
            cfg.causal = True
            samples["ar"] = [text(r) for r in gen_ar(tr, prompt, grng)[:3]]
        if mode in ("diff", "mixed"):
            cfg.causal = False
            samples.update({f"diff_{k}steps": [text(r) for r in gen_diff(tr, prompt, k, grng)[:3]] for k in (4, 16, 54)})
        for k, v in samples.items():
            print(f"--- {k}")
            for r in v:
                print(repr(r))
        results[mode] = dict(val=hist, samples=samples, seconds=time.time() - t0)
    json.dump(dict(args=vars(a), results=results), open(os.path.join(a.out, "results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
