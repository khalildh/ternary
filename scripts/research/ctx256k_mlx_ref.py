"""A float16 MLX reference for scripts/research/ctx256k_gpu.py's timings: what "competitive" means on this GPU for the
integer hybrid's shapes at long context (prefill and per-token decode). Python / MLX because it is the reference that
the tern decoder's speed is compared against, not a model of ours: random weights, the same shapes.

The shapes are next6-l8's (runs/next6-l8: d768, 12 layers, 8 heads of DH 96, the local / global map of its
window.npy: 36 global heads, the other 60 local with a window of 512 and 1 sink), the triadic FFN as its matrix work
(x W_xy^T (2F = 160), the F^2 = 6400 pair products x_i y_j, C^T (6400 -> D)), RMSNorm, RoPE, and the two-level head
(group scores, then the chosen group's member logits) on the last position. Attention is mx.fast.scaled_dot_product_
attention (fused, lower-right causal) in chunks of the prompt (chunked prefill: the global heads' K / V kept for the
whole context, the local heads' only for their window), float16 everywhere.

    uv run python scripts/research/ctx256k_mlx_ref.py [T=32768,65536,262144] [chunk=4096] [decode=32] [out=FILE]
"""
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ternary.paths import RUNS  # noqa: E402

D, NL, H, DH, F, V, NG = 768, 12, 8, 96, 80, 177147, 243
W, SINKS = 512, 1


def windows():
    w = np.load(RUNS / "next6-l8" / "window.npy")
    return [[int(w[1 + l * H + h]) == 0 for h in range(H)] for l in range(NL)]   # True: a global head


class Ref:
    def __init__(self, glob):
        mx.random.seed(0)
        r = lambda *s: (mx.random.normal(s) * (s[-1] ** -0.5)).astype(mx.float16)
        self.glob = glob
        self.L = [dict(qkv=r(3 * D, D), o=r(D, D), xy=r(2 * F, D), C=r(D, F * F), g1=mx.ones((D,), mx.float16),
                       g2=mx.ones((D,), mx.float16)) for _ in range(NL)]
        self.E = r(V, D)
        self.G = r(NG, D)
        self.members = mx.array(np.arange(V).reshape(NG, -1)[:, :V // NG])
        self.gi = [mx.array([h for h in range(H) if g[h]]) for g in glob]
        self.li = [mx.array([h for h in range(H) if not g[h]]) for g in glob]
        self.reset()

    def reset(self, Tmax=0):
        # the global heads' keys / values (1, hg, Tmax, DH), the whole context preallocated: a prefill chunk attends to
        # the prefix (a slice), a decode step to the whole buffer under a mask (no copy of the prefix per token)
        self.Tmax = Tmax
        self.Kg = [mx.zeros((1, self.gi[l].size, Tmax, DH), mx.float16) for l in range(NL)]
        self.Vg = [mx.zeros((1, self.gi[l].size, Tmax, DH), mx.float16) for l in range(NL)]
        self.Kl = [None] * NL       # (1, hl, <= SINKS + W - 1, DH): the local heads' sink + last W - 1 positions
        self.Vl = [None] * NL
        self.pos = 0

    def ffn(self, p, x):
        xy = x @ p["xy"].T
        a, b = xy[..., :F], xy[..., F:]
        pairs = (a[..., :, None] * b[..., None, :]).reshape(*x.shape[:-1], F * F)
        return pairs @ p["C"].T

    def layer(self, l, x, p0):
        p = self.L[l]
        n = x.shape[1]
        h = mx.fast.rms_norm(x, p["g1"], 1e-5)
        qkv = (h @ p["qkv"].T).reshape(1, n, 3, H, DH).transpose(2, 0, 3, 1, 4)
        q = mx.fast.rope(qkv[0], DH, traditional=False, base=10000.0, scale=1.0, offset=p0)
        k = mx.fast.rope(qkv[1], DH, traditional=False, base=10000.0, scale=1.0, offset=p0)
        v = qkv[2]
        out = mx.zeros((1, H, n, DH), mx.float16)
        li = self.li[l]
        sc = DH ** -0.5
        gi = self.gi[l]
        if gi.size:
            self.Kg[l][:, :, p0:p0 + n] = k[:, gi]
            self.Vg[l][:, :, p0:p0 + n] = v[:, gi]
            if n > 1:
                og = mx.fast.scaled_dot_product_attention(q[:, gi], self.Kg[l][:, :, :p0 + n], self.Vg[l][:, :, :p0 + n],
                                                          scale=sc, mask="causal")
            else:
                og = mx.fast.scaled_dot_product_attention(q[:, gi], self.Kg[l], self.Vg[l], scale=sc,
                                                          mask=self.valid[None, None, None, :])
            out[:, gi] = og
        if li.size:
            kl, vl = k[:, li], v[:, li]
            Kc = kl if self.Kl[l] is None else mx.concatenate([self.Kl[l], kl], axis=2)
            Vc = vl if self.Vl[l] is None else mx.concatenate([self.Vl[l], vl], axis=2)
            kp = np.concatenate([np.arange(min(SINKS, p0)), np.arange(max(SINKS, p0 - W + 1), p0), p0 + np.arange(n)])
            qp = p0 + np.arange(n)
            m = (kp[None, :] <= qp[:, None]) & ((kp[None, :] < SINKS) | (qp[:, None] - kp[None, :] < W))
            ol = mx.fast.scaled_dot_product_attention(q[:, li], Kc, Vc, scale=sc, mask=mx.array(m))
            out[:, li] = ol
            # keep the sink and the last W - 1 positions
            e = p0 + n
            keep = np.concatenate([np.arange(min(SINKS, e)), np.arange(max(SINKS, e - W + 1), e)])
            idx = mx.array(np.searchsorted(kp, keep))
            self.Kl[l] = Kc[:, :, idx]
            self.Vl[l] = Vc[:, :, idx]
        o = out.transpose(0, 2, 1, 3).reshape(1, n, D) @ p["o"].T
        x = x + o
        return x + self.ffn(p, mx.fast.rms_norm(x, p["g2"], 1e-5))

    def head(self, x):
        h = x[:, -1]
        g = mx.argmax(h @ self.G.T, axis=-1)
        mem = self.members[g[0]]
        return mem[mx.argmax(h @ self.E[mem].T, axis=-1)]

    def forward(self, tok):
        x = self.E[tok][None]
        p0 = self.pos
        if tok.shape[0] == 1:
            self.valid = mx.arange(self.Tmax) <= p0
        for l in range(NL):
            x = self.layer(l, x, p0)
        self.pos += tok.shape[0]
        return self.head(x)


def run(T, chunk, ndec):
    m = Ref(windows())
    toks = mx.array(np.random.default_rng(0).integers(0, V, T + ndec), mx.int32)
    m.reset(min(chunk, T))
    mx.eval(m.forward(toks[:min(chunk, T)]))                 # warm up the kernels
    m.reset(T + ndec)
    mx.reset_peak_memory()
    t0 = time.time()
    for a in range(0, T, chunk):
        y = m.forward(toks[a:min(a + chunk, T)])
        mx.eval(y, *m.Kg, *m.Vg, *[k for k in m.Kl + m.Vl if k is not None])
    pre = time.time() - t0
    t1 = time.time()
    y = toks[T:T + 1]
    for i in range(ndec):
        y = m.forward(y.reshape(1))
        mx.eval(y, *m.Kg, *m.Vg, *[k for k in m.Kl + m.Vl if k is not None])
    dec = (time.time() - t1) / max(ndec, 1)
    return {"T": T, "chunk": chunk, "prefill_s": round(pre, 2), "decode_ms_per_token": round(1000 * dec, 2),
            "peak_gb": round(mx.get_peak_memory() / 2**30, 2), "tok_s_prefill": round(T / pre)}


def main():
    opts = dict(a.split("=", 1) for a in sys.argv[1:])
    res = []
    for T in [int(t) for t in opts.get("T", "32768,65536,262144").split(",")]:
        r = run(T, int(opts.get("chunk", "4096")), int(opts.get("decode", "32")))
        print(json.dumps(r), flush=True)
        res.append(r)
    if "out" in opts:
        Path(opts["out"]).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
