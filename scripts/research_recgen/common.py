"""Shared pieces of the recursive-generalization pilot (docs/recursive_generalization.md): a lean, read-only loader for
an integer hybrid checkpoint (only the matrices of the layers needed, E as an int16 memmap: the full
intref_hybrid_decode.load_params copies E to int64, ~1 GB), the exact integer forward up to a layer (lens/patching.py
HybridRef.forward's arithmetic: tern/intref_hybrid.py Trainer.forward with the checkpoint's YaRN tables and
quantized queries), and the held-out windows.

Python, not tern: it reuses the integer reference (tern/intref_hybrid.py) and the lens/ / bilinear/ conventions.
"""

import os
from pathlib import Path

import numpy as np

from tern import intref_hybrid as IH
from tern import intref_hybrid_decode as HD
from tern import intref_train as RT
from ternary.paths import DATA, RUNS
from ternary.tokens import BOS

I64 = np.int64
RUN = RUNS / "next6"
OUT = RUNS / "recgen"
FINAL = 317449
STEPS = [31744, 39680, 47616, 79360, 158720, 190464, 198400, 238080, 269824, 293632, 309504, 317440, 317449]
LAYERS = [2, 6, 10]
VALID = DATA / "mix-next" / "valid.bin"
WLEN = 64                      # tokens per window, BOS first (BOS never counts)


class Ckpt:
    """The integer weights of layers 0..nl-1 of a checkpoint (int8 forward copies as int64), read-only."""

    def __init__(self, step, nl):
        d = str(RUN / f"step_{step}")
        cfg = IH.Cfg.load(str(RUN))
        cfg.yarn = HD.rope_of(d)
        cfg.qlevels = HD.qlevels_of(d)
        cfg.window = HD.window_of(d)
        cfg.ropeint = HD.ropeint_of(d)     # the integer RoPE tables, or libm's (ropeint.npy = [0]): ckpt_tables
        assert HD.rope_glob_of(d) == IH.ROPE_GLOB_DEFAULT and not getattr(cfg, "GATE", 0), \
            "rope_glob / output gates: not handled here (lens/patching.py HybridRef runs them)"
        assert cfg.window is None, "local heads: not handled here"
        self.cfg, self.step, self.nl = cfg, step, nl
        ld = lambda n: np.load(os.path.join(d, n + ".npy"))  # noqa: E731
        self.E16 = np.load(os.path.join(d, "E.npy"), mmap_mode="r")
        self.Ee = np.asarray(ld("E.e"), I64)
        self.W, self.e, self.g = {}, {}, {}
        for l in range(nl):
            for m in ("qkv", "o", "xy", "C"):
                n = f"{l}.{m}"
                self.W[n] = IH.w8(np.asarray(ld(n), I64))
                self.e[n] = np.asarray(ld(n + ".e"), I64)
            for gname in ("ga", "gm"):
                self.g[f"{l}.{gname}"] = np.asarray(ld(f"{l}.{gname}"), I64).reshape(-1)
        self.tables = {}

    def table(self, T):
        if T not in self.tables:
            self.tables[T] = IH.ckpt_tables(self.cfg, T)
        return self.tables[T]

    def forward(self, toks, layers, want_heads=False, want_probs=None):
        """toks (B, T). Per layer in `layers`: codes a^ (N, 2F) float32 (c8 ac / 2^32: the l2-normalized halves, as
        bilinear.core code_values), the FFN output y (N, D) int64 Q16, and with want_heads the attention heads'
        outputs O (N, D) Q16 before the output projection. want_probs: a layer whose attention probabilities
        (B, H, T, T) Q15 to return too."""
        c0 = self.cfg
        toks = np.asarray(toks)
        B, T = toks.shape
        c = IH.Cfg(c0.V, c0.D, c0.NL, c0.H, c0.F, c0.KVQ, B, T, c0.CQ, D0=c0.D0, NG=getattr(c0, "NG", 0))
        D, F, N = c.D, c.F, B * T
        table, tableq = self.table(T)
        W, e, g = self.W, self.e, self.g
        t = toks.reshape(-1)
        E8 = IH.w8(np.asarray(self.E16[t], I64))
        x = IH.clampc(IH.rshr(E8 * self.Ee[t][:, None], 16), IH.I32MAX)          # IH.embed on the rows used
        out = {}
        for l in range(max(layers) + 1):
            hq, ha, _ = RT.inorm(x, g[f"{l}.ga"], c.D0)
            qkv = IH.lin(hq, ha, W[f"{l}.qkv"], e[f"{l}.qkv"], 20, IH.QKV_MAX)
            q = IH.q_quant(IH.rope(qkv[:, :D], c, tableq), c, c0.qlevels)
            k = IH.kv_quant(IH.rope(qkv[:, D:2 * D], c, table), c)
            v = IH.kv_quant(qkv[:, 2 * D:], c)
            if want_probs == l:
                out["probs"] = IH.probs(q, k, c)
            O = IH.attend(q, k, v, c)
            o8, ao = IH.quant(O)
            xm = IH.clampc(x + IH.lin(o8, ao, W[f"{l}.o"], e[f"{l}.o"], 16, IH.I32MAX), IH.I32MAX)
            mq, ma, _ = RT.inorm(xm, g[f"{l}.gm"], c.D0)
            p = IH.lin(mq, ma, W[f"{l}.xy"], e[f"{l}.xy"], 16, IH.P_MAX)
            c8, ac, _ = IH.codes(p, c)
            xy, axy = IH.pair(c8, ac, c)
            acc = IH.mm(xy, W[f"{l}.C"].T)
            a2 = IH.rshr(axy * IH.sqd(c.D0), 14)
            mult = IH.rshr(a2[:, None] * e[f"{l}.C"][None, :], 34)
            y = IH.clampc(IH.rshr(acc * mult, 22), IH.I32MAX)
            if l in layers:
                a = np.empty((N, 2 * F), np.float32)
                a[:, :F] = c8[:, :F] * (ac[:, 0:1] / 2.0 ** 32)
                a[:, F:] = c8[:, F:] * (ac[:, 1:2] / 2.0 ** 32)
                out[l] = {"codes": a, "y": y, "c8": c8.astype(np.int8)}
                if want_heads:
                    out[l]["O"] = O
            x = IH.clampc(xm + y, IH.I32MAX)
        return out

    def C_real(self, l):
        return self.W[f"{l}.C"].astype(np.float64) * (self.e[f"{l}.C"][:, None] / 2.0 ** 32)


def windows(n, seed=0):
    """n windows of WLEN tokens from data/mix-next/valid.bin (held out: never trained on), BOS first, at random
    non-overlapping offsets (a fixed seed). Returns (n, WLEN) int64."""
    v = np.memmap(VALID, dtype=np.uint32, mode="r")
    L = WLEN - 1
    rng = np.random.default_rng(seed)
    starts = np.sort(rng.choice(len(v) // L, n, replace=False)) * L
    w = np.zeros((n, WLEN), I64)
    w[:, 0] = BOS
    for i, s in enumerate(starts):
        w[i, 1:] = v[s:s + L]
    return w


def tokenizer():
    from ternary.tokens import Tokenizer
    return Tokenizer(RUN / "tokenizer.json")


def rss_gb():
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


OUT.mkdir(parents=True, exist_ok=True)
_ = Path
