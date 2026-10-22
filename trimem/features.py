"""The memory's predictions as projector input rows (docs/trimem.md, docs/vlm.md's projector path).

At a position where the memory answers, the row is the answer's identity and the memory's confidence:

    g = [ E[v] / rms(E[v])  (D: the model's own embedding of the top candidate v)  |  8 onehot(bucket) (NB) ]

then int8 rows with a Q24 unit (phase0/vlm_data.py int8_rows: RMS 1, absmax int8). bucket = (order index, one
candidate only, total count >= 2): 4 per order. The projector (D x DI, DI = D + NB_PAD) adds lin(row) to the
position's embedding input (tern/intref_hybrid.py Trainer.forward: at every row with a feature, whatever the token;
-1: none, the plain embedding bit for bit). The rows depend only on (bucket, v) and the embedding, so a data dir
stores one row per (bucket, v) pair used, and an evaluation computes them on the fly.
"""

import numpy as np

NB_PAD = 16             # bucket channels (4 per order, up to 4 orders)
ONEHOT = 8.0            # the bucket channel's value against the embedding part's RMS 1


def int8_rows(f):
    """phase0/vlm_data.py int8_rows (copied: that module's import pulls the data paths)."""
    g = np.asarray(f, np.float64)
    g = g / np.sqrt(np.maximum((g * g).mean(axis=-1, keepdims=True), 1e-12))
    m = np.maximum(np.abs(g).max(axis=-1, keepdims=True), 1e-12)
    return np.round(g * (127.0 / m)).astype(np.int8), np.round(m[..., 0] * (2.0 ** 24 / 127)).astype(np.int32)


def bucket_of(pred, orders):
    """0 .. 4 len(orders) - 1, or -1 when the memory is silent."""
    if pred.order == 0:
        return -1
    return 4 * orders.index(pred.order) + 2 * (len(pred.ids) == 1) + (pred.total >= 2)


def position_keys(preds, orders, V):
    """(T,) int64: bucket V + top candidate at each position, -1 where the memory is silent."""
    out = np.full(len(preds), -1, np.int64)
    for t, pr in enumerate(preds):
        b = bucket_of(pr, orders)
        if b >= 0:
            out[t] = b * V + pr.top()[0]
    return out


def feature_rows(E, keys, V):
    """int8 rows (len(keys), D + NB_PAD) and Q24 units of keys (bucket V + token); E: (V, D) real embedding rows."""
    keys = np.asarray(keys, np.int64)
    b, v = keys // V, keys % V
    e = np.asarray(E, np.float64)[v]
    e = e / np.sqrt(np.maximum((e * e).mean(axis=1, keepdims=True), 1e-12))
    oh = np.zeros((len(keys), NB_PAD))
    oh[np.arange(len(keys)), b] = ONEHOT
    return int8_rows(np.concatenate([e, oh], axis=1))


def img_inputs(E, preds, orders):
    """(F8 (T, DI) int64, FA (T) int64): the projector inputs of a sequence (zero where the memory is silent)."""
    V = len(E)
    keys = position_keys(preds, orders, V)
    T, DI = len(keys), E.shape[1] + NB_PAD
    F8, FA = np.zeros((T, DI), np.int64), np.zeros(T, np.int64)
    has = keys >= 0
    if has.any():
        f8, fa = feature_rows(E, keys[has], V)
        F8[has], FA[has] = f8, fa
    return F8, FA
