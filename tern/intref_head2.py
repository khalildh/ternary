"""The two-level (class-factored) output head of the integer hybrid: the exact reference (the spec).

docs/next_pretraining.md "The output head for 3^11 tokens" decided it; docs/integer_hybrid.md "Two-level head" has the
options. The vocabulary is split by a fixed map groups (V,) into NG groups of S = V / NG tokens each (every group the
same size; a group's tokens in ascending id order are its slots 0..S-1: `members`), and

    p(token) = p(group(token) | h) p(token | group, h)

with p(group | h) an integer softmax over the NG group scores and p(token | group, h) an integer softmax over the S
token scores of that group. The scores (Q16, as the flat head's logits):

    group scores   gl = lin(hf, G)    G (NG, D): the group scorer, int16 master + Q32 row scales like every matrix of
                                      the model (its own parameters, "grp", untied), int8 copy G8 = rshr(P, 8)
    token scores   l  = lin(hf, E)    the tied embedding E's rows (int8 or trit), as the flat head: only the target's
                                      (training) or the scored groups' (inference) rows are needed

(lin as tern/intref_hybrid.py: rshr(acc rshr(a e, 24), 16) clamped to +-(2^31 - 1); a token's score is the flat head's
logit, element by element, so a group's scores are the flat logits at its members.)

Training (the loss replaces the flat cross-entropy; no flat loss): per row with target y in group g,

    loss  = [iln(Sg) - (gl_g - mg)] + [iln(St) - (l_y - mt)]          (Q16 nats: -log p(g) - log p(y | g))
    dgl   = pg - onehot(g)        over the NG groups                  (Q24)
    dl_v  = pt_v - onehot(y)      for the S tokens v of g, 0 elsewhere (Q24)

with m = the max, S = sum iexp(s - m) (Q30), p = ((iexp(s - m) << 24) + S / 2) // S over each softmax's own set (the
flat loss's formulas, tern/intref_train.py loss, restricted). So the gradients reach G's rows (all NG: dgl is dense), the
target group's E rows only (dl is 0 off the group) and h through both: dh = satc(dX(dl, E) + dX(dgl, G)), dG = dW(dgl,
hf), E's head gradient dW(dl, hf) (tern/intref_hybrid.py lin_dx / lin_dw; dl stored dense over V, so the flat head's
kernels compute it unchanged; its zero columns quantize to 0). A target < 0 (masked): loss 0, dgl = dl = 0.

Inference: the probabilities in Q30 at each level (the same integer softmax at 30 fraction bits: Q15 or Q24 would round
an in-group probability below 2^-16 / 2^-25 to 0), multiplied in 64 bits:

    pg_g = ((iexp(gl_g - mg) << 30) + Sg / 2) // Sg,  pt_v = ((iexp(l_v - mt) << 30) + St / 2) // St,
    p(v)  = rshr(pg_g pt_v, 30)                                         (Q30; pg, pt <= 2^30, the product < 2^61)

    full distribution   every group's softmax on its own (exact in one block: max, then sum; groups in any order)
    sampling            group then token (exact: the same distribution as the product), each level by the decoder's
                        integer sampler (tern/intref_hybrid_decode.py sample) on that level's scores; the temperature
                        and top-k apply per level (temperature 1, top-k 0: exactly p(v))
    greedy (certified)  the argmax of the full distribution (max p(v), ties: the lowest id) by scoring groups in order
                        of pg (largest first, ties: the lower group id): score the group, keep the best token; stop
                        before a group whose pg is below the best p found (p(v) <= pg_g for every v of g, since pt <=
                        2^30): no unscored token can reach it (a token with an equal p might have a lower id, so a
                        group with pg equal to the best is still scored)
"""

import numpy as np

from . import intref as R
from . import intref_hybrid as H
from . import intref_train as RT

I64 = np.int64
F_P = 30                # inference probabilities: Q30
S_MAX = 1024            # tokens per group (the GPU kernels' shared arrays): 3^6 = 729 fits
NG_MAX = 1024           # groups (3^5 = 243 fits)


# ------------------------------------------------------------------ the map

def check_groups(groups, V):
    """(NG, S, members (NG, S) int64: each group's tokens in ascending id order) of a token -> group map (V,): every
    group 0..NG-1 the same size S = V / NG."""
    g = np.asarray(groups).reshape(-1)
    assert len(g) == V, f"groups: {len(g)} entries for a vocabulary of {V}"
    assert np.issubdtype(g.dtype, np.integer), f"groups: integer group ids expected, not {g.dtype}"
    g = g.astype(I64)
    NG = int(g.max()) + 1
    assert g.min() >= 0, "groups: negative group id"
    cnt = np.bincount(g, minlength=NG)
    S = V // NG
    assert NG * S == V and (cnt == S).all(), f"groups: {NG} groups of sizes {cnt.min()}..{cnt.max()}, want {V} / NG each"
    assert 2 <= NG <= NG_MAX and S <= S_MAX, f"groups: {NG} groups of {S} (2 <= NG <= {NG_MAX}, S <= {S_MAX})"
    members = np.argsort(g, kind="stable").reshape(NG, S).astype(I64)
    return NG, S, members


def balanced_groups(V, NG, order=None):
    """A balanced map for tests: the tokens of `order` (default: ids 0..V-1; e.g. by frequency) dealt in blocks of S =
    V / NG: order[k] goes to group k // S."""
    S = V // NG
    assert NG * S == V
    order = np.arange(V) if order is None else np.asarray(order, I64)
    g = np.zeros(V, I64)
    g[order] = np.arange(V) // S
    return g


def init_grp(PE, eE, groups):
    """The group scorer's initialization from E (integers only): row g = the mean of its members' real rows. With
    w = sum_{v in g} E8_v e_v (Q32 real), mean = (2 w + S) // (2 S) (round half up), m = max |mean| per row, e_g =
    max(1, (2 m + 127) // 254) (round(m / 127)), P = clip((512 mean + e_g) // (2 e_g), +-32512) (round(256 mean /
    e_g)): its real row W8 e_g / 2^32 is the mean row up to the int8 rounding. Returns (P (NG, D), e (NG,))."""
    E8 = H.w8(np.asarray(PE, I64))
    eE = np.asarray(eE, I64)
    NG, S, members = check_groups(groups, len(eE))
    w = (E8 * eE[:, None])[members].sum(axis=1)             # (NG, D): |.| <= S 127 2^29 < 2^51
    mean = (2 * w + S) // (2 * S)
    m = np.abs(mean).max(axis=1)
    e = np.maximum(1, (2 * m + 127) // 254)
    P = np.clip((512 * mean + e[:, None]) // (2 * e[:, None]), -H.QMAX16, H.QMAX16)
    return P.astype(I64), e.astype(I64)


# ------------------------------------------------------------------ training: the two-level loss

def group_logits(fq, fa, G8, eG):
    """The group scores (N, NG) Q16 of the final norm's rows (fq int8, fa Q24)."""
    return H.lin(fq, fa, G8, eG, 16, H.I32MAX)


def _xent(lg, t, valid):
    """intref_train.loss over the columns where valid (N, K) is true: (lv (N,) Q16, dl (N, K) Q24, 0 off valid)."""
    lg = np.asarray(lg, I64)
    neg = np.iinfo(I64).min // 4
    m = np.where(valid, lg, neg).max(axis=-1, keepdims=True)
    e = np.where(valid, R.iexp(np.where(valid, lg - m, 0)), 0)
    S = e.sum(axis=-1, keepdims=True)
    p = ((e << RT.F_PL) + (S >> 1)) // S
    tgt = np.take_along_axis(lg, t[:, None], axis=-1)[:, 0]
    lv = RT.iln(S[:, 0]) - (tgt - m[:, 0])
    onehot = np.arange(lg.shape[-1])[None, :] == t[:, None]
    return lv, np.where(valid, p - (onehot.astype(I64) << RT.F_PL), 0)


def loss2(logits, gl, tgt, groups):
    """The two-level loss of the flat logits (N, V) (only the target group's columns are read) and the group scores gl
    (N, NG) against tgt (N): (lv (N,) Q16, dl (N, V) Q24, dgl (N, NG) Q24); a target < 0 has loss 0, dl = dgl = 0."""
    groups = np.asarray(groups, I64)
    t = np.asarray(tgt, I64)
    keep = t >= 0
    y = np.where(keep, t, 0)
    g = groups[y]
    lg_g, dgl = _xent(gl, g, np.ones(np.shape(gl), bool))
    lv_t, dl = _xent(logits, y, groups[None, :] == g[:, None])
    lv = lg_g + lv_t
    if keep.all():
        return lv, dl, dgl
    return np.where(keep, lv, 0), np.where(keep[:, None], dl, 0), np.where(keep[:, None], dgl, 0)


# ------------------------------------------------------------------ inference

def isoft(s, f=F_P):
    """The integer softmax of each row of scores s (..., K) (Q16) at f fraction bits: (iexp(s - m) << f + S / 2) // S."""
    s = np.asarray(s, I64)
    m = s.max(axis=-1, keepdims=True)
    e = R.iexp(s - m)
    S = e.sum(axis=-1, keepdims=True)
    return ((e << f) + (S >> 1)) // S


def full_dist(gl, logits, groups):
    """p(v) Q30 for every token v (N, V) from the group scores (N, NG) and the flat logits (N, V): group by group."""
    gl, lg = np.atleast_2d(np.asarray(gl, I64)), np.atleast_2d(np.asarray(logits, I64))
    NG, S, members = check_groups(groups, lg.shape[-1])
    pg = isoft(gl)
    out = np.zeros(lg.shape, I64)
    for g in range(NG):
        pt = isoft(lg[:, members[g]])
        out[:, members[g]] = R.rshr(pg[:, g:g + 1] * pt, F_P)
    return out


def group_order(pg):
    """Group ids by pg descending, ties by the lower id."""
    pg = np.asarray(pg, I64)
    return np.lexsort((np.arange(len(pg)), -pg))


def greedy(gl, scores, members):
    """The certified argmax of one row: gl (NG,) the group scores, scores(g) -> (S,) the token scores of group g (in
    members[g] order). Returns (token, its p Q30, groups scored)."""
    pg = isoft(np.asarray(gl, I64))
    best_p, best_t, n = -1, -1, 0
    for g in group_order(pg):
        if int(pg[g]) < best_p:
            break
        p = R.rshr(pg[g] * isoft(np.asarray(scores(int(g)), I64)), F_P)
        n += 1
        mx = int(p.max())
        tok = int(members[g][p == mx].min())
        if mx > best_p or (mx == best_p and tok < best_t):
            best_p, best_t = mx, tok
    return best_t, best_p, n


def sample(gl, scores, members, temp, top_k, seed, ctr, row, rows):
    """One draw of row `row` of `rows` (temp Q16 > 0; temp <= 0: greedy): the group by the decoder's sampler on gl with
    the PRNG element row, then the token by it on the group's scores with element rows + row."""
    from . import intref_hybrid_decode as HD
    if temp <= 0:
        return greedy(gl, scores, members)[0]
    g = HD.sample(np.asarray(gl, I64), temp, top_k, seed, ctr, row)
    j = HD.sample(np.asarray(scores(g), I64), temp, top_k, seed, ctr, rows + row)
    return int(members[g][j])


def logprob(gl, logits, y, groups):
    """log p(y) in Q16 (<= 0) of each row: -(the two-level loss of target y)."""
    lv, _, _ = loss2(np.atleast_2d(logits), np.atleast_2d(gl), np.atleast_1d(np.asarray(y, I64)), groups)
    return -lv
