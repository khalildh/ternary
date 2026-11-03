"""Are a trained proxy's gated-conv channels a privileged basis? For each conv layer of a checkpoint (lfm3/lm.py
--ckpt), the channel activations y = C * conv_K(B * x) (before the output projection) on held-out text, measured per
unit along (a) the channel basis and (b) random orthonormal directions of the same space:
  kurtosis     excess kurtosis of the unit's activations (heavy tails: a unit that is mostly quiet, sometimes large);
  top-type     the share of a unit's top 1 % |activations| that falls on its single most frequent current token type
               (selectivity for one token);
  top-types-5  the same for its 5 most frequent types.
A privileged basis shows up as channels well above the random directions. Also the attention layers' head-output
coordinates (concatenated head outputs before wo) as a comparison basis.
usage: python -m lfm3.privileged CKPT [lm.py model options, as trained] [--windows 32]
"""

import pickle
import sys

import jax
import jax.numpy as jnp
import numpy as np

from lfm3 import lm


def stats(Y, tok, rng, nrand=1):
    """(channel basis, random basis) mean of the three measures over units; Y (N, D) activations, tok (N,) types."""
    def measure(Z):
        Zc = Z - Z.mean(0)
        k = (Zc ** 4).mean(0) / np.maximum((Zc ** 2).mean(0) ** 2, 1e-12) - 3
        n = max(1, len(Z) // 100)
        top = np.argsort(-np.abs(Zc), axis=0)[:n]               # (n, D)
        t1, t5 = [], []
        for d in range(Z.shape[1]):
            _, c = np.unique(tok[top[:, d]], return_counts=True)
            c = np.sort(c)[::-1]
            t1.append(c[0] / n)
            t5.append(c[:5].sum() / n)
        return np.array([np.mean(k), np.median(k), np.mean(t1), np.mean(t5)])
    ch = measure(Y)
    rd = np.mean([measure(Y @ np.linalg.qr(rng.normal(size=(Y.shape[1], Y.shape[1])))[0]) for _ in range(nrand)], 0)
    return ch, rd


def main():
    ck = sys.argv[1]
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    import argparse
    ap = argparse.ArgumentParser()
    for k, d in (("--layers", ""), ("--data", "data/lfm3_books"), ("--grope", "full"), ("--seq", 256),
                 ("--window", 64), ("--sinks", 0), ("--conv-k", 7), ("--dim", 128), ("--heads", 4),
                 ("--gtheta", 10000.0), ("--stheta", 10000.0), ("--windows", 32)):
        ap.add_argument(k, type=type(d), default=d)
    for k in ("--gate", "--qknorm", "--sandwich"):
        ap.add_argument(k, action="store_true")
    a, _ = ap.parse_known_args()
    a.kinds = a.layers.split(",")
    with open(ck, "rb") as f:
        params, _ = pickle.load(f)
    params = jax.tree_util.tree_map(jnp.asarray, params)
    valid = np.fromfile(f"{a.data}/valid.bin", np.uint16).astype(np.int32)
    rng = np.random.default_rng(3)
    tok = np.stack([valid[s:s + a.seq] for s in rng.integers(0, len(valid) - a.seq, a.windows)])
    freqs = lm.layer_freqs(a)
    acts = {}
    x = params["emb"][jnp.asarray(tok)]
    for li, (p, kind, f) in enumerate(zip(params["layers"], a.kinds, freqs)):
        h = lm.rmsnorm(x, p["n1"])
        if kind == "conv":
            T = h.shape[1]
            b, c, xx = jnp.split(h @ p["win"], 3, -1)
            yp = jnp.pad(b * xx, ((0, 0), (a.conv_k - 1, 0), (0, 0)))
            acts[f"{li} conv"] = c * sum(p["cw"][j] * yp[:, a.conv_k - 1 - j:a.conv_k - 1 - j + T]
                                         for j in range(a.conv_k))
            y = lm.conv_layer(p, h, a)
        else:
            B, T, D = h.shape
            H = a.heads
            hd = lambda z: z.reshape(B, T, H, D // H)      # noqa: E731
            q, k, v = hd(h @ p["wq"]), hd(h @ p["wk"]), hd(h @ p["wv"])
            if a.qknorm:
                q, k = lm.rmsnorm(q, p["qn"]), lm.rmsnorm(k, p["kn"])
            pos = jnp.arange(T, dtype=jnp.float32)
            o = lm.attention(lm.rope(q, pos, f), lm.rope(k, pos, f), v, kind, a, 1 << 30)
            if a.gate:
                o = o * jax.nn.sigmoid(h @ p["wg"])[..., None]
            acts[f"{li} {kind}"] = o.reshape(B, T, D)
            y = o.reshape(B, T, D) @ p["wo"]
        if a.sandwich:
            y = lm.rmsnorm(y, p["pn1"])
        x = x + y
        z = (jax.nn.silu(lm.rmsnorm(x, p["n2"]) @ p["w1"]) * (lm.rmsnorm(x, p["n2"]) @ p["w3"])) @ p["w2"]
        x = x + (lm.rmsnorm(z, p["pn2"]) if a.sandwich else z)
    flat = tok.reshape(-1)
    print(f"{ck}: {a.windows} windows x {a.seq} tokens; per layer, channel basis vs random rotation:")
    print("  layer       kurtosis mean (median)          top-1 type share        top-5 types share")
    for name, Y in acts.items():
        ch, rd = stats(np.asarray(Y).reshape(-1, Y.shape[-1]).astype(np.float64), flat, rng)
        print(f"  {name:10s}  {ch[0]:6.2f} ({ch[1]:5.2f}) vs {rd[0]:5.2f} ({rd[1]:5.2f})   "
              f"{ch[2]:.3f} vs {rd[2]:.3f}           {ch[3]:.3f} vs {rd[3]:.3f}", flush=True)


if __name__ == "__main__":
    main()
