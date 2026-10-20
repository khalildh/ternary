"""Writing facts into the triadic FFN cubes (docs/fact_editing.md).

Two methods, both changing only the cubes C of the chosen layers (the codes, attention, embeddings stay as they are):

  grad   gradient steps on the cubes only, on the facts' target tokens (cross-entropy, teacher-forced): for C the
         gradient is sum_t sqrt(D) err_t (x) xy_t, so plain SGD is the delta rule C += lr err (x) key with the
         pair code as the key. The steps run through the int8 write (FloatHybrid.quantized_cube, straight-through).
         Optional preservation: + kl * KL(original || edited) on neighbor prompts and ordinary text.
  rome   a closed-form write (ROME / MEMIT): per fact a residual delta delta* at the key positions is optimized
         (the edit's v*), then dC = R^T K (lam S + K^T K)^-1 with K the keys (pair codes at the key positions),
         R = delta* / sqrt(D) and S the keys' second moment on ordinary text (trace 1; without text: S = I / F^2,
         the minimum-norm write as lam -> 0).
         Several layers: MEMIT's spreading, the residual still missing at the last edited layer divided over the
         layers left, layer by layer from the first.

Key positions (`pos`): "last" (the prompt's last token and the target tokens but the last: where the target is
predicted), "subject" (the subject's last token, ROME's choice: the edit must reach the answer through attention),
"all". They select where the delta acts while it is computed; the edited checkpoint applies the cube everywhere.
"""

import math

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

from . import model as M


def encode_fact(tok, f, prompt=None):
    """(ids, n_prompt, subject_last): [BOS] + prompt + target ids."""
    prompt = f["prompt"] if prompt is None else prompt
    p = [0] + tok.encode(prompt)
    t = tok.encode(f["target"])
    i = prompt.find(f["subject"])
    sub = len(p) - 1
    if i >= 0:
        pre = [0] + tok.encode(prompt[:i + len(f["subject"])])
        if p[:len(pre)] == pre:
            sub = len(pre) - 1
    return p + t, len(p), sub


def batch(tok, facts, pos="last"):
    """Padded (ids, targets, loss mask, key mask) arrays (B, T) of the facts' exact prompts + targets."""
    enc = [encode_fact(tok, f) for f in facts]
    T = max(len(e[0]) for e in enc) - 1
    B = len(enc)
    x = np.zeros((B, T), np.int32)
    y = np.zeros((B, T), np.int32)
    lm = np.zeros((B, T), np.float32)
    km = np.zeros((B, T), np.float32)
    for b, (ids, n, sub) in enumerate(enc):
        L = len(ids) - 1
        x[b, :L], y[b, :L] = ids[:-1], ids[1:]
        lm[b, n - 1:L] = 1
        if pos == "last":
            km[b, n - 1:L] = 1
        elif pos == "subject":
            km[b, sub] = 1
        elif pos == "all":
            km[b, :L] = 1
        else:
            raise ValueError(pos)
    return x, y, lm, km


def text_windows(path, n, T, offset):
    """n windows of T + 1 tokens of a .bin (uint16) from offset."""
    a = np.memmap(path, dtype=np.uint16, mode="r")
    return [np.asarray(a[offset + i * T:offset + (i + 1) * T], np.int32) for i in range(n)]


def ce(logits, y, m):
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    nll = -mx.take_along_axis(lp, mx.array(y)[..., None], axis=-1)[..., 0]
    return (nll * m).sum() / m.sum()


def kl(ref_lp, logits, m):
    lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    return ((mx.exp(ref_lp) * (ref_lp - lp)).sum(-1) * m).sum() / m.sum()


class Preserve:
    """The preservation set: padded prompts (neighbors, unrelated) and text windows, with the original
    model's log-probabilities."""

    def __init__(self, fm, tok, prompts, windows):
        seqs = [[0] + tok.encode(p) for p in prompts] + [list(w) for w in windows]
        T = max(len(s) for s in seqs)
        self.x = np.zeros((len(seqs), T), np.int32)
        m = np.zeros((len(seqs), T), np.float32)
        for i, s in enumerate(seqs):
            self.x[i, :len(s)] = s
            m[i, :len(s)] = 1
        self.m = mx.array(m)
        lg = fm.forward(self.x)
        self.ref = lg - mx.logsumexp(lg, axis=-1, keepdims=True)
        mx.eval(self.ref)


def edit_grad(fm, tok, facts, layers, pos="last", steps=40, lr=1.0, opt="sgd", kl_w=0.0, preserve=None,
              target_loss=0.02, log=print):
    """Method grad: returns {l: dC}."""
    x, y, lm, km = batch(tok, facts, pos)
    lm, km = mx.array(lm), mx.array(km)
    dmask = None if pos == "all" else km
    D, F2 = fm.D, fm.F * fm.F
    params = {str(l): mx.zeros((D, F2)) for l in layers}

    def loss_fn(p):
        d = {int(k): v for k, v in p.items()}
        L = ce(fm.forward(x, d, dmask=dmask), y, lm)
        if kl_w > 0 and preserve is not None:
            L = L + kl_w * kl(preserve.ref, fm.forward(preserve.x, d), preserve.m)
        return L

    vg = mx.value_and_grad(loss_fn)
    o = optim.SGD(learning_rate=lr) if opt == "sgd" else optim.Adam(learning_rate=lr)
    for s in range(steps):
        L, g = vg(params)
        o.update(params, g)
        mx.eval(params, o.state)
        if s % 10 == 0 or s == steps - 1:
            log(f"  step {s} loss {L.item():.4f}")
        if kl_w == 0 and L.item() < target_loss:
            log(f"  step {s} loss {L.item():.4f} (done)")
            break
    return {int(k): np.array(v) for k, v in params.items()}


def key_moment(fm, layer, windows, chunk=8):
    """The pair codes' second moment E[k k^T] (F^2, F^2) at a layer on text windows (float64)."""
    F2 = fm.F * fm.F
    S = np.zeros((F2, F2))
    n = 0
    for i in range(0, len(windows), chunk):
        x = np.stack(windows[i:i + chunk])
        col = {}
        fm.forward(x, collect=col)
        k = np.array(col[layer][0], dtype=np.float64).reshape(-1, F2)
        S += k.T @ k
        n += len(k)
    return S / n


def optimize_residual(fm, tok, facts, layer, pos, steps=150, lr=0.1, decay=1e-4, log=print):
    """ROME's v*: a residual delta (B, T, D) added after `layer` at the key positions that makes the targets likely.
    Returns (delta (B, T, D) numpy, key mask)."""
    x, y, lm, km = batch(tok, facts, pos)
    lm, kmx = mx.array(lm), mx.array(km)
    p = {"d": mx.zeros((x.shape[0], x.shape[1], fm.D))}

    def loss_fn(p):
        d = p["d"] * kmx[..., None]
        lg = fm.forward(x, add={layer: d})
        return ce(lg, y, lm) + decay * (d * d).sum() / kmx.sum()

    vg = mx.value_and_grad(loss_fn)
    o = optim.Adam(learning_rate=lr)
    for s in range(steps):
        L, g = vg(p)
        o.update(p, g)
        mx.eval(p, o.state)
    d = np.array(p["d"]) * km[..., None]
    log(f"  v*: loss {L.item():.4f}, |delta| per key {np.linalg.norm(d, axis=-1).sum() / km.sum():.2f}")
    return d, km


def parse_sparse(spec):
    """'mag:0.05', 'cols:256', 'scols:256', 'rows:64' or a comma-separated combination -> {kind: value}."""
    out = {}
    for part in filter(None, (spec or "").split(",")):
        k, v = part.split(":")
        if k not in ("mag", "cols", "scols", "rows"):
            raise ValueError(f"--sparse {part}: mag:FRACTION, cols:N, scols:N, rows:N")
        out[k] = float(v) if k == "mag" else int(v)
    return out


def sparse_solve(K, R, A, S, sp):
    """The write dC (D, F^2) = R^T K A^-1 under the sparsity spec sp (parse_sparse):
      cols:N   only the N pair columns where the keys are largest (sum over keys of |k_j|), re-solved: the least-
               squares write restricted to those columns, dC_J = R^T K_J A_JJ^-1 (A's other columns dropped)
      scols:N  the same with the columns ranked by |S^-1 k| (the direction ROME's rank-one update writes)
      rows:N   only the N output dimensions where the residual R is largest (the rows of the least-squares
               problem are independent, so the kept rows are already optimal)
      mag:f    then keep the largest fraction f of |dC| (plain magnitude pruning, no re-solve)."""
    F2 = K.shape[1]
    J = np.arange(F2)
    if "cols" in sp or "scols" in sp:
        if "scols" in sp:
            w = np.abs(np.linalg.solve(S + 1e-6 * np.trace(S) / F2 * np.eye(F2), K.T)).sum(1)
            n = sp["scols"]
        else:
            w = np.abs(K).sum(0)
            n = sp["cols"]
        J = np.sort(np.argsort(-w)[:n])
    dC = np.zeros((R.shape[1], F2))
    dC[:, J] = np.linalg.solve(A[np.ix_(J, J)], K[:, J].T @ R).T
    if "rows" in sp:
        keep = np.argsort(-np.linalg.norm(R, axis=0))[:sp["rows"]]
        m = np.zeros(R.shape[1], bool)
        m[keep] = True
        dC[~m] = 0
    if "mag" in sp:
        k = max(1, int(round(sp["mag"] * dC.size)))
        thr = np.partition(np.abs(dC).ravel(), dC.size - k)[dC.size - k]
        dC[np.abs(dC) < thr] = 0
    return dC


def edit_rome(fm, tok, facts, layers, pos="last", lam=1.0, moment=None, steps=150, lr=0.1, log=print, prior=None,
              keys=None, sparse=None):
    """Method rome (MEMIT for several layers): returns {l: dC}. moment: {l: E[k k^T]} (None: lam I).
    prior: {l: P (F^2, F^2)} added to the normal matrix, e.g. the sum of earlier edits' K^T K (sequential editing:
    the write then keeps the earlier keys' outputs, as MEMIT's C0 keeps the text's); keys: {} filled with {l: K}.
    sparse: a sparsity spec (parse_sparse; sparse_solve)."""
    sp = parse_sparse(sparse) if isinstance(sparse, str) else (sparse or {})
    layers = sorted(layers)
    top = layers[-1]
    x, _, _, km = batch(tok, facts, pos)
    delta, km = optimize_residual(fm, tok, facts, top, pos, steps, lr, log=log)
    col = {}
    fm.forward(x, collect=col)
    z = np.array(col[top][1]) + delta                     # the wanted residual after the top layer
    sel = km.reshape(-1) > 0
    deltas = {}
    F2 = fm.F * fm.F
    for i, l in enumerate(layers):
        col = {}
        fm.forward(x, deltas, collect=col)
        K = np.array(col[l][0], dtype=np.float64).reshape(-1, F2)[sel]
        h = np.array(col[top][1], dtype=np.float64).reshape(-1, fm.D)[sel]
        R = (z.reshape(-1, fm.D)[sel] - h) / (len(layers) - i) / math.sqrt(fm.D)
        A = K.T @ K + lam * (moment[l] if moment is not None else np.eye(F2) / F2)   # both of trace lam
        if prior is not None and l in prior:
            A += prior[l]
        if keys is not None:
            keys[l] = K
        if sp:
            dC = sparse_solve(K, R, A, moment[l] if moment is not None else np.eye(F2) / F2, sp)
        else:
            dC = np.linalg.solve(A, K.T @ R).T            # (D, F^2) = R^T K A^-1
        deltas[l] = mx.array(dC.astype(np.float32))
        log(f"  layer {l}: {len(K)} keys, |dC| {np.linalg.norm(dC):.3f}, residual left {np.linalg.norm(R):.3f}")
    return {l: np.array(v) for l, v in deltas.items()}
