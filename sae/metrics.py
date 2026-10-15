"""SAE metrics on held-out rows (sae/train.py Rows): reconstruction, sparsity, dead latents, code overlaps.

- fvu: sum |x - x_hat|^2 / sum |x - mean x|^2 (fraction of variance unexplained), and the mean cosine of x_hat to x
  (both around b_dec-free means: the raw rows).
- l0: mean nonzeros per code (topk: <= k, the ReLU can zero some; trit: exactly k).
- dead: the fraction of the m latents never active on the held-out rows; freq: latents active on more than 10% /
  1% of the rows, and the usage entropy (bits; log2 m = uniform).
- overlap: the mean number of shared active latents between the codes of row pairs: random pairs (a random code
  pair would share k^2 / m), adjacent tokens of a window, the same token id in different contexts, different token
  ids; for signed codes also the fraction of shared latents whose signs agree.
"""

import numpy as np

from . import model as SM


def codes(p, cfg, rows, batch=4096):
    """(idx (n, k), vals (n, k), x_hat (n, d)) of rows (raw units)."""
    I, V, XH = [], [], []
    for a in range(0, len(rows.x), batch):
        x = rows.x[a:a + batch]
        i, v, _, _ = SM.encode(p, cfg, x)
        I.append(i)
        V.append(v)
        XH.append(SM.reconstruct(p, cfg, x))
    return np.concatenate(I), np.concatenate(V), np.concatenate(XH)


def pair_overlap(idx, vals, a, b, chunk=4096):
    """For row pairs (a[j], b[j]): (shared active latents, of those the ones with equal signs)."""
    sh, ag = [], []
    for s in range(0, len(a), chunk):
        ia, ib = idx[a[s:s + chunk]], idx[b[s:s + chunk]]
        va, vb = vals[a[s:s + chunk]], vals[b[s:s + chunk]]
        eq = (ia[:, :, None] == ib[:, None, :]) & (va[:, :, None] != 0) & (vb[:, None, :] != 0)
        sh.append(eq.sum(axis=(1, 2)))
        ag.append((eq & (va[:, :, None] * vb[:, None, :] > 0)).sum(axis=(1, 2)))
    return np.concatenate(sh) if sh else np.zeros(0), np.concatenate(ag) if ag else np.zeros(0)


def overlap_stats(idx, vals, tok, off, n_pairs=20000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(idx)
    out = {}

    def put(name, a, b):
        if len(a) == 0:
            return
        s, g = pair_overlap(idx, vals, a, b)
        out[name] = float(s.mean())
        out[name + "_sign_agree"] = float(g.sum() / max(s.sum(), 1))
        out[name + "_pairs"] = int(len(a))

    a = rng.integers(0, n, n_pairs)
    b = rng.integers(0, n, n_pairs)
    keep = a != b
    put("random", a[keep], b[keep])
    adj = np.nonzero(off[1:] == off[:-1] + 1)[0]
    if len(adj):
        adj = adj[rng.permutation(len(adj))[:n_pairs]]
        put("adjacent", adj, adj + 1)
    # the same token id in two contexts: pairs within groups of equal ids
    o = np.argsort(tok, kind="stable")
    st = tok[o]
    same = np.nonzero(st[1:] == st[:-1])[0]
    if len(same):
        same = same[rng.permutation(len(same))[:n_pairs]]
        put("same_token", o[same], o[same + 1])
    diff = keep & (tok[a] != tok[b])
    put("diff_token", a[diff], b[diff])
    return out


def evaluate(p, cfg, rows, n_pairs=20000):
    idx, vals, xh = codes(p, cfg, rows)
    x = rows.x.astype(np.float64)
    err = ((x - xh) ** 2).sum()
    var = ((x - x.mean(axis=0)) ** 2).sum()
    cos = (x * xh).sum(axis=1) / (np.linalg.norm(x, axis=1) * np.linalg.norm(xh, axis=1) + 1e-12)
    nz = vals != 0
    cnt = np.bincount(idx[nz], minlength=cfg.m)
    freq = cnt / len(idx)
    pr = cnt / max(cnt.sum(), 1)
    ent = float(-(pr[pr > 0] * np.log2(pr[pr > 0])).sum())
    met = dict(rows=int(len(idx)), fvu=float(err / var), cos=float(cos.mean()), l0=float(nz.sum(axis=1).mean()),
               dead=float(np.mean(cnt == 0)), freq_gt_10pct=float(np.mean(freq > 0.1)),
               freq_gt_1pct=float(np.mean(freq > 0.01)), usage_entropy_bits=ent, uniform_bits=float(np.log2(cfg.m)),
               random_baseline=float(cfg.k * cfg.k / cfg.m))
    if cfg.kind != "topk":
        lv, c = np.unique(np.abs(vals[nz]), return_counts=True)
        met["levels"] = {str(int(v)): int(n) for v, n in zip(lv, c)}
        met["exactly_k"] = bool((nz.sum(axis=1) == cfg.k).all())
    met["overlap"] = overlap_stats(idx, vals, rows.tok, rows.off, n_pairs)
    return met


def summary(met):
    o = met["overlap"]
    parts = [f"fvu {met['fvu']:.4f}", f"cos {met['cos']:.4f}", f"L0 {met['l0']:.1f}", f"dead {met['dead']:.3f}",
             f"freq>10% {met['freq_gt_10pct']:.4f}", f"entropy {met['usage_entropy_bits']:.2f}/{met['uniform_bits']:.2f} bits"]
    ov = [f"{k} {o[k]:.2f}" for k in ("random", "adjacent", "same_token", "diff_token") if k in o]
    return "eval: " + ", ".join(parts) + "\noverlap (shared latents; random code pair " + \
        f"{met['random_baseline']:.3f}): " + ", ".join(ov)
