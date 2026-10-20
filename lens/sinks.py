"""Attention sinks and massive activations of a trace (docs/chat.md, Inspect: "Heads and outliers").

Computed from a lens/inspector.py Trace, no new forward:

- per layer and head, the mean over query positions q >= 1 of the attention on position 0 (`sink`), on the previous
  token q - 1 (`prev`), on itself (`self`), and the mean distance sum_k p(q, k) (q - k) (`dist`); a head is a "sink"
  head when its share on position 0 is above `sink` (0.5: Xiao et al. 2023, "Efficient Streaming Language Models with
  Attention Sinks": heads that park their attention on the first token when they have nothing to do), else a
  "previous-token" head when its share on q - 1 is above `prev`, else a "self" head when its share on q is above
  `self_`, else "mixed". At q = 1 the previous token is position 0: both shares count it.
- per layer, the residual stream after the layer (x[l + 1]): the `top` dimensions by their largest |value| over the
  positions, each with its ratio to the median |value| of the whole (T, D) stream (Sun et al. 2024, "Massive
  Activations in Large Language Models": a few dimensions, at a few positions such as the first token, ~1000x the
  median) and the positions that carry it (|value| >= half the dimension's largest, the largest first);
- per layer, the norm of position 0's residual (after the layer) over the median norm of the other positions.
"""

import numpy as np


def head_stats(attn):
    """(sink, prev, self, dist), each (H,), of one layer's (H, T, T) probabilities, over query positions >= 1
    (None when T == 1: no query has a past)."""
    a = np.asarray(attn, dtype=np.float64)
    T = a.shape[-1]
    if T < 2:
        return None
    q = np.arange(1, T)
    sink = a[:, 1:, 0].mean(-1)
    prev = a[:, q, q - 1].mean(-1)
    self_ = a[:, q, q].mean(-1)
    d = (q[:, None] - np.arange(T)[None, :]).clip(0)            # (T - 1, T): q - k on the past, 0 on the future
    dist = (a[:, 1:, :] * d).sum(-1).mean(-1)
    return sink, prev, self_, dist


def kind(sink, prev, self_, thr_sink=0.5, thr_prev=0.5, thr_self=0.5):
    if sink > thr_sink:
        return "sink"
    if prev > thr_prev:
        return "previous-token"
    if self_ > thr_self:
        return "self"
    return "mixed"


def massive(x, top=8, carry=0.5):
    """The top dims of one residual stream (T, D) by max |value| over positions: [{dim, max_abs, ratio, positions}]."""
    a = np.abs(np.asarray(x, dtype=np.float64))
    med = float(np.median(a))
    mx = a.max(0)
    dims = np.argsort(-mx, kind="stable")[:top]
    out = []
    for d in dims:
        col = a[:, d]
        pos = [int(t) for t in np.argsort(-col, kind="stable") if col[t] > 0 and col[t] >= carry * mx[d]]
        out.append({"dim": int(d), "max_abs": float(mx[d]), "ratio": float(mx[d] / med) if med > 0 else None,
                    "positions": pos[:16]})
    return out, med


def sinks(trace, top=8, sink=0.5, prev=0.5, self_=0.5):
    """{T, n_layers, heads, thresholds, heads: [...], massive: [...], pos0_norm_ratio: [per layer]} (module doc)."""
    T, L = len(trace.ids), trace.n_layers
    H = int(np.asarray(trace.attn[0]).shape[0])
    heads = []
    for l in range(L):
        s = head_stats(trace.attn[l])
        for h in range(H):
            if s is None:
                heads.append({"layer": l, "head": h, "sink": None, "prev": None, "self": None, "dist": None,
                              "kind": "mixed"})
                continue
            v = [float(z[h]) for z in s]
            heads.append({"layer": l, "head": h, "sink": v[0], "prev": v[1], "self": v[2], "dist": v[3],
                          "kind": kind(v[0], v[1], v[2], sink, prev, self_)})
    mas, ratios = [], []
    for l in range(L):
        x = np.asarray(trace.x[l + 1], dtype=np.float64)
        dims, med = massive(x, top)
        mas.append({"layer": l, "median_abs": med, "dims": dims})
        n = np.sqrt((x * x).sum(-1))
        m = float(np.median(n[1:])) if T > 1 else 0.0
        ratios.append(float(n[0] / m) if m > 0 else None)
    return {"T": T, "n_layers": L, "heads_per_layer": H, "top": int(top),
            "thresholds": {"sink": sink, "prev": prev, "self": self_},
            "heads": heads, "massive": mas, "pos0_norm_ratio": ratios}
