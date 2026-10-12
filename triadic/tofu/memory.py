"""A triadic memory layer on a frozen pretrained LLM (mlx-lm, Llama family), written per author.

The backbone never changes. After decoder layer L, every token reads the memory and adds the result to
the residual stream:

    h_L <- h_L + scale * sum_{i,j} sx_i * sy_j * M[x_i * n + y_j]

x and y are sparse ternary codes (p of n positions, signs): x from the token's own hidden state h_L(t),
y from the previous token's h_L(t-1), each through a fixed random projection (triadic/README.md section
16 uses the same top-p codes). The keys come from layers 0..L of the frozen model, so they never depend on
the memory.

A write for one author is the table of rows that minimizes the loss on that author's QA pairs, trained
with only that table in the memory (independent mode) or with the memory so far underneath (sequential
mode). It is stored as int32 fixed point (value * 2^F). The memory is the integer sum of the writes:

    independent:  M = sum_a dM_a, every dM_a computed against the empty memory. Erasing author a
                  (M - dM_a) gives exactly the memory the other authors' writes produce: the
                  retrained memory, bit for bit (checked by hash).
    sequential:   dM_a is computed on top of dM_1 + ... + dM_{a-1}, so later writes depend on a;
                  unlearning is approximate (subtract, gradient ascent, GradDiff, NPO in run.py).
"""

import hashlib

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx_lm.models.base import create_attention_mask


class Backbone:
    """A frozen mlx-lm decoder (model.model.{embed_tokens, layers, norm}) split after layer `layer`."""

    def __init__(self, model, layer):
        self.model = model
        self.inner = model.model
        self.layer = layer
        self.dim = model.args.hidden_size
        n = len(self.inner.layers)
        if not 0 <= layer < n - 1:
            raise ValueError(f"--layer must be in 0..{n - 2} (the model has {n} layers)")
        model.freeze()

    def head(self, h):
        h = self.inner.norm(h)
        if hasattr(self.model, "lm_head"):
            return self.model.lm_head(h)
        return self.inner.embed_tokens.as_linear(h)

    def lower(self, tokens, cache=None):
        """Hidden states after layer L, without the memory (the keys' input)."""
        h = self.inner.embed_tokens(tokens)
        mask = create_attention_mask(h, cache[0] if cache else None)
        for i, layer in enumerate(self.inner.layers[: self.layer + 1]):
            h = layer(h, mask, cache=cache[i] if cache else None)
        return h

    def upper(self, h, cache=None, positions=None):
        """Logits from the hidden states after layer L (memory read already added). positions: flat indices
        (b * T + t) to compute logits for, (N, V) instead of (B, T, V): the 128k-wide head is the largest
        activation, and a write needs it only where an answer token is predicted."""
        mask = create_attention_mask(h, cache[self.layer + 1] if cache else None)
        for i, layer in enumerate(self.inner.layers[self.layer + 1 :], start=self.layer + 1):
            h = layer(h, mask, cache=cache[i] if cache else None)
        if positions is not None:
            h = h.reshape(-1, h.shape[-1])[positions]
        return self.head(h)


class Keys:
    """Sparse ternary codes of the hidden states: p of n positions with signs, x from h(t), y from h(t-1)."""

    def __init__(self, dim, n, p, seed):
        rng = np.random.default_rng(seed)
        self.n, self.p = n, p
        self.Px = mx.array(rng.standard_normal((dim, n)).astype(np.float32) / np.sqrt(dim))
        self.Py = mx.array(rng.standard_normal((dim, n)).astype(np.float32) / np.sqrt(dim))

    def _code(self, h, P):
        z = mx.fast.rms_norm(h.astype(mx.float32), None, 1e-6) @ P
        pos = mx.argpartition(-mx.abs(z), kth=self.p - 1, axis=-1)[..., : self.p]
        return pos, mx.sign(mx.take_along_axis(z, pos, axis=-1))

    def __call__(self, h, prev=None):
        """Rows (B, T, p^2) int32 and weights (B, T, p^2) float32 of every token's pairs. prev: h(t-1) of the
        first token (generation continues a sequence); without it the first token pairs with itself."""
        first = h[:, :1] if prev is None else prev
        hp = mx.concatenate([first, h[:, :-1]], axis=1)
        px, sx = self._code(h, self.Px)
        py, sy = self._code(hp, self.Py)
        B, T, p = px.shape
        idx = (px[..., :, None] * self.n + py[..., None, :]).reshape(B, T, p * p)
        w = (sx[..., :, None] * sy[..., None, :]).reshape(B, T, p * p)
        return idx.astype(mx.int32), w


def read(table, idx, w, scale):
    """scale * sum_k w[..., k] * table[idx[..., k]]: (B, T, D)."""
    return scale * (w[..., None] * table[idx]).sum(axis=-2)


def masked_ce(logits, tokens, loss_mask):
    """Mean cross-entropy of the next tokens where loss_mask (of the target) is 1."""
    lp = nn.losses.cross_entropy(logits[:, :-1].astype(mx.float32), tokens[:, 1:], reduction="none")
    m = loss_mask[:, 1:].astype(mx.float32)
    return (lp * m).sum() / mx.maximum(m.sum(), 1)


class Batch:
    """A padded batch with the frozen layer-L states and keys computed once."""

    def __init__(self, bb, keys, tokens, loss_mask, valid):
        self.tokens = mx.array(tokens)
        self.loss_mask = mx.array(loss_mask)
        self.h = mx.stop_gradient(bb.lower(self.tokens))
        self.idx, w = keys(self.h)
        self.w = w * mx.array(valid, dtype=mx.float32)[..., None]   # padding reads nothing, gets no write
        # the positions that predict an answer token, and those tokens
        b, t = np.nonzero(np.asarray(loss_mask)[:, 1:])
        T = np.asarray(tokens).shape[1]
        self.pred_pos = mx.array((b * T + t).astype(np.int32))
        self.targets = mx.array(np.asarray(tokens)[b, t + 1].astype(np.int32))
        mx.eval(self.h, self.idx, self.w)

    def rows(self):
        idx, w = np.array(self.idx), np.array(self.w)
        return np.unique(idx[w != 0]).astype(np.int64)


def loss_with(bb, batch, table, scale, base=None):
    """Mean answer-token loss of the batch with the memory read from `table` (indexed by batch.idx), plus a
    fixed `base` read; logits only at the answer-predicting positions."""
    r = read(table, batch.idx, batch.w, scale)
    if base is not None:
        r = r + base
    logits = bb.upper(batch.h + r.astype(batch.h.dtype), positions=batch.pred_pos)
    return nn.losses.cross_entropy(logits.astype(mx.float32), batch.targets, reduction="mean")


def write(bb, batch, scale, steps, lr, base_table=None):
    """Train one author's write: a table over the rows its tokens read, starting at 0, with Adam.
    base_table: the memory underneath (sequential mode), read but not trained. Returns (rows, values,
    loss before, loss after)."""
    rows = batch.rows()
    local = mx.array(np.clip(np.searchsorted(rows, np.array(batch.idx)), 0, max(len(rows) - 1, 0)).astype(np.int32))
    local_batch = _with_idx(batch, local)
    base = None
    if base_table is not None:
        base = mx.stop_gradient(read(base_table, batch.idx, batch.w, scale))
    params = {"W": mx.zeros((len(rows), bb.dim), dtype=mx.float32)}
    opt = optim.Adam(learning_rate=lr)

    def f(params):
        return loss_with(bb, local_batch, params["W"], scale, base)

    vg = mx.value_and_grad(f)
    first = None
    for _ in range(steps):
        loss, g = vg(params)
        params = opt.apply_gradients(g, params)
        mx.eval(params, opt.state, loss)
        first = loss.item() if first is None else first
    last = f(params).item()
    return rows, np.array(params["W"]), first, last


def _with_idx(batch, idx):
    b = object.__new__(Batch)
    b.tokens, b.loss_mask, b.h, b.w = batch.tokens, batch.loss_mask, batch.h, batch.w
    b.pred_pos, b.targets = batch.pred_pos, batch.targets
    b.idx = idx
    return b


def quantize(values, F):
    q = np.rint(values.astype(np.float64) * (1 << F))
    if np.abs(q).max(initial=0) >= 2**31:
        raise OverflowError("a write does not fit int32 fixed point: lower --frac-bits")
    return q.astype(np.int32)


class Memory:
    """The integer memory: a sum of fixed-point writes (n^2 rows of D values, int64)."""

    def __init__(self, n, dim, F):
        self.M = np.zeros((n * n, dim), dtype=np.int64)
        self.F = F

    def add(self, rows, q, sign=1):
        self.M[rows] += sign * q.astype(np.int64)
        return self

    def copy(self):
        m = Memory.__new__(Memory)
        m.M, m.F = self.M.copy(), self.F
        return m

    def table(self):
        return mx.array((self.M / float(1 << self.F)).astype(np.float32))

    def digest(self):
        return hashlib.sha256(np.ascontiguousarray(self.M).tobytes()).hexdigest()
