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


# ------------------------------------------------------------------ training: the gathered head
#
# The two-level loss reads only the target group's logits, and its dlogits are 0 off that group, so training computes
# per row only the target group's S token scores (and the NG group scores): the same integers as loss2 on the full
# logits, the head's products (forward, dX, dW of E) costing N S D instead of N V D. The error quantizers draw the
# flat (row, token) element of the dense (N, V) stream, r = lowbias32((n V + v + key) mod 2^32), so every draw is the
# dense path's (tests/test_head2.py proves gathered == dense: the logits, the loss, dX and dW). Only the computed
# logits are clamped and counted (the dense path also counted the forward clamps of the logits off the target group,
# which the loss never read). A masked row (target < 0) computes no logits (its row of lg is 0).

def target_rows(tgt, groups):
    """Each row's target group and its members: (keep (N,) bool, g (N,) the target's group (0 when masked), slot (N,)
    the target's position in it, idx (N, S) the group's members (ascending ids))."""
    groups = np.asarray(groups, I64)
    NG, S, members = check_groups(groups, len(groups))
    t = np.asarray(tgt, I64)
    keep = t >= 0
    y = np.where(keep, t, 0)
    g = groups[y]
    slot = np.zeros(len(groups), I64)
    slot[members.reshape(-1)] = np.tile(np.arange(S), NG)
    return keep, g, slot[y], members[g]


def gathered_logits(fq, fa, E8, eE, tgt, groups):
    """The flat logits of each unmasked row at its target group's members only: lg (N, S) Q16 (members order; a masked
    row 0) and idx (N, S) the members (H.lin's integers element by element; the clamps counted on these alone)."""
    keep, g, _, idx = target_rows(tgt, groups)
    fq, fa, E8, eE = (np.asarray(a, I64) for a in (fq, fa, E8, eE))
    lg = np.zeros(idx.shape, I64)
    for gg in np.unique(g[keep]):
        rows = np.nonzero(keep & (g == gg))[0]
        mem = idx[rows[0]]
        acc = H.mm(fq[rows], E8[mem].T)
        mult = rshr_(fa[rows][:, None] * eE[mem][None, :], 24)
        lg[rows] = H.clampc(rshr_(acc * mult, 16), H.I32MAX)
    return lg, idx


def rshr_(v, s):
    return R.rshr(v, s)


def loss2g(lg, gl, tgt, groups):
    """loss2 on the gathered logits lg (N, S): (lv (N,) Q16, dlg (N, S) Q24, dgl (N, NG) Q24); a masked row: 0s."""
    keep, g, slot, _ = target_rows(tgt, groups)
    lg_g, dgl = _xent(gl, g, np.ones(np.shape(gl), bool))
    lv_t, dlg = _xent(lg, slot, np.ones(np.shape(lg), bool))
    lv = lg_g + lv_t
    return np.where(keep, lv, 0), np.where(keep[:, None], dlg, 0), np.where(keep[:, None], dgl, 0)


def head_dx(dlg, idx, eE, E8, V, seed, ctr):
    """H.lin_dx(dl, eE, E8, seed, ctr) of the dense dl (N, V) that is dlg at idx and 0 elsewhere: per row w = dlg e
    (the zeros don't move the row's max), its int8 SR with the dense stream's draws at n V + idx, acc = sum_j q_j E8[idx_j]."""
    from . import intref_bwd as B
    w = np.asarray(dlg, I64) * np.asarray(eE, I64)[idx]
    m = np.abs(w).max(axis=-1)
    k = np.maximum(R.bitlen(m) - 30, 0)
    w2 = rshr_(w, k[:, None])
    m2 = np.abs(w2).max(axis=-1)
    mm = np.maximum(m2, 1)[:, None]
    v = np.abs(w2) * 127
    q0 = v // mm
    rem = v - q0 * mm
    r = B.rnd32(np.arange(len(w))[:, None] * V + idx, B.prng_key(seed, ctr))
    q = np.sign(w2) * (q0 + (r * mm < (rem << 32)))
    c = ((m2 << 8) + 63) // 127
    E8 = np.asarray(E8, I64)
    acc = np.einsum("nj,njd->nd", q, E8[idx]) if len(q) * idx.shape[1] * E8.shape[1] <= 1 << 24 else \
        np.stack([q[n] @ E8[idx[n]] for n in range(len(q))])
    return H.satc(rshr_(acc * c[:, None], (40 - k)[:, None]))


def head_dw(dlg, idx, a, X8, V, seed, ctr):
    """H.lin_dw(dl, a, X8, 24, seed, ctr) (E's head gradient, Q20 (V, D)) of the dense dl that is dlg at idx: a token's
    channel scale is over the rows whose target group holds it (the other rows' u is 0), its draws the dense stream's
    at n V + v, G[v] = sum over those rows of q X8; a token of no row's target group gets 0 (as the dense path)."""
    from . import intref_bwd as B
    u = np.asarray(dlg, I64) * np.asarray(a, I64)[:, None]
    N, S = u.shape
    X8 = np.asarray(X8, I64)
    G = np.zeros((V, X8.shape[1]), I64)
    k = np.zeros(V, I64)
    M = np.ones(V, I64)
    key = B.prng_key(seed, ctr)
    gid = idx[:, 0]                                  # (a group's first member identifies it)
    for g0 in np.unique(gid):
        rows = np.nonzero(gid == g0)[0]
        mem = idx[rows[0]]
        ug = u[rows]
        kg = np.maximum(R.bitlen(np.abs(ug).max(axis=0)) - H.W_BITS, 0)
        ug = rshr_(ug, kg[None, :])
        Mg = np.maximum(np.abs(ug).max(axis=0), 1)
        v = np.abs(ug) * 127
        q0 = v // Mg[None, :]
        rem = v - q0 * Mg[None, :]
        r = B.rnd32(rows[:, None] * V + mem[None, :], key)
        q = np.sign(ug) * (q0 + (r * Mg[None, :] < (rem << 32)))
        G[mem] = H.mm(q.T, X8[rows])
        k[mem], M[mem] = kg, Mg
    z = G * M[:, None]
    sh = k + H.F_GW - 24 - 24
    z = np.where(sh[:, None] >= 0, np.clip(z, -(1 << 50), 1 << 50) << np.maximum(sh, 0)[:, None],
                 rshr_(z, np.maximum(-sh, 0)[:, None]))
    out = B.rdivs(z, 127)
    H.SAT_G["n"] += int(np.count_nonzero(np.abs(out) > H.I32MAX))
    return np.clip(out, -H.I32MAX, H.I32MAX)


# ------------------------------------------------------------------ distillation: KL(teacher || the two-level student)

def _soft(lg):
    """intref_hybrid.kl_loss's softmax of each row (last axis): (p Q24, log p Q16)."""
    lg = np.asarray(lg, I64)
    m = lg.max(axis=-1, keepdims=True)
    e = R.iexp(lg - m)
    S = e.sum(axis=-1, keepdims=True)
    return ((e << RT.F_PL) + (S >> 1)) // S, (lg - m) - RT.iln(S[..., 0])[..., None]


def teacher_dist(tlogits, tgl, groups):
    """The teacher's distribution over all tokens in members order (N, NG, S): (p Q24, log p Q16). A flat teacher (tgl
    None): kl_loss's softmax over V; a two-level teacher (its group scores tgl, the same map): the product group by
    group, p = rshr(pg pt, 24), log p = log pg + log pt."""
    NG, S, members = check_groups(groups, np.shape(tlogits)[-1])
    lt = np.asarray(tlogits, I64)
    if tgl is None:
        p, lp = _soft(lt)
        return p[:, members], lp[:, members]
    pg, lpg = _soft(tgl)
    pt, lpt = _soft(lt[:, members])
    return R.rshr(pg[..., None] * pt, RT.F_PL), lpg[..., None] + lpt


def kl2_loss(logits, gl, tlogits, tgl, tgt, groups):
    """KL(teacher || student) of a two-level student (teacher=; docs/integer_hybrid.md "Two-level head"): the student's
    log q(v) = log q(g) + log q(v | g) from its group scores gl (N, NG) and logits (N, V) (each level kl_loss's
    softmax), the teacher's pT (teacher_dist); loss = rshr(sum_v rshr(pT (log pT - log q), 16), 8) (Q16, as kl_loss).
    Its gradient: with PT(g) = sum_{v in g} pT(v), dgl = q(g) - PT(g), dl_v = rshr(PT(g) q(v | g), 24) - pT(v) (Q24).
    Returns (loss (N,), dl (N, V), dgl (N, NG)); a target < 0 (masked): 0s. Every group's logits are read: the dense
    head (not the gathered one)."""
    NG, S, members = check_groups(groups, np.shape(logits)[-1])
    ls = np.asarray(logits, I64)
    qg, lqg = _soft(gl)
    qt, lqt = _soft(ls[:, members])
    pT, lpT = teacher_dist(tlogits, tgl, groups)
    lv = R.rshr(R.rshr(pT * (lpT - (lqg[..., None] + lqt)), 16).sum(axis=(1, 2)), 8)
    PT = pT.sum(axis=-1)
    dgl = qg - PT
    dl = np.zeros(ls.shape, I64)
    dl[:, members] = R.rshr(PT[..., None] * qt, RT.F_PL) - pT
    keep = np.asarray(tgt, I64) >= 0
    return np.where(keep, lv, 0), np.where(keep[:, None], dl, 0), np.where(keep[:, None], dgl, 0)


# ------------------------------------------------------------------ distillation on the teacher's top k (teacher_topk=)
#
# The flat top-k KL (intref_hybrid.kl_topk_loss: the teacher's k most likely tokens T and one tail bucket) with the
# student's probability q(v) = q(g) q(v | g) through its two-level product. Only the group scores (all NG) and the token
# scores of the touched groups (the groups holding a token of T, at most k) are read: the dlogits are 0 in every other
# group, so a teacher's part per position is k tokens (a cache, the trainer's teacher_cache=, keeps those) and the
# student needs the touched groups' rows of E only (the gradient reaches the group scorer, the touched groups' E rows
# and h).

def teacher_part_flat(idx, a, St):
    """A flat teacher's part (intref_hybrid.teacher_topk: indices, a = l - m, S) as (pt Q24, log pt Q16) on T, the
    formulas of kl_topk_loss (S of a masked row may be 0: max(S, 1))."""
    St = np.maximum(np.asarray(St, I64), 1)[:, None]
    a = np.asarray(a, I64)
    return ((R.iexp(a) << RT.F_PL) + (St >> 1)) // St, a - RT.iln(St[:, 0])[:, None]


def teacher_topk2(tlogits, tgl, groups, k):
    """A two-level teacher's part: T = the k tokens of the largest key pg(g) pt(v | g) (Q48: the exact product of its
    two Q24 levels, kl_loss's softmax at each; ties: the lower id), in ascending id order (N, k); its p = rshr(key, 24)
    (teacher_dist's p, Q24) and log p = log pg + log pt (Q16) on T. Returns (idx, lpt, pt): a cache keeps lpt in the
    place of the flat part's a, and pt."""
    NG, S, members = check_groups(groups, np.shape(tlogits)[-1])
    lt = np.asarray(tlogits, I64)
    pg, lpg = _soft(tgl)
    pt, lpt = _soft(lt[:, members])
    key = np.zeros(lt.shape, I64)
    lp = np.zeros(lt.shape, I64)
    key[:, members] = pg[..., None] * pt
    lp[:, members] = lpg[..., None] + lpt
    cols = np.broadcast_to(np.arange(lt.shape[-1], dtype=I64), lt.shape)
    idx = np.sort(np.lexsort((cols, -key), axis=-1)[..., :k], axis=-1)
    return idx, np.take_along_axis(lp, idx, -1), R.rshr(np.take_along_axis(key, idx, -1), RT.F_PL)


def kl2_topk_loss(logits, gl, idx, pt, lpt, tgt, groups):
    """KL(teacher || student) of a two-level student on the teacher's top k tokens T and one tail bucket (teacher_topk=K
    with head=two; docs/integer_hybrid.md "Two-level head"). idx (N, k): T (ascending ids), pt (Q24) and lpt (Q16) the
    teacher's p and log p on T (teacher_part_flat or teacher_topk2). The student, per row: q(g), log q(g) over the NG
    group scores (kl_loss's softmax); for each touched group g (one holding a token of T) q(v | g), log q(v | g) over
    its members' logits and q(v) = rshr(q(g) q(v | g), 24), log q(v) = log q(g) + log q(v | g). The tails: the
    teacher's Pr = max(2^24 - sum_T pt, 0), the student's Qr = sum_{untouched h} q(h) + sum_{v touched, not in T} q(v)
    (Q = max(Qr, 1)), and

        loss = rshr(sum_T rshr(pt (lpt - log q), 16) + [Pr > 0] rshr(Pr (iln(Pr << 6) - iln(Q << 6)), 16), 8)  (Q16)

    (kl_topk_loss's formula with q for ps: the KL of the two distributions coarsened to T and the tail). Its gradient
    is the cross-entropy's against the target r = pt on T and the teacher's tail spread as the student's mass, r(v) =
    (Pr q(v) + Q / 2) // Q off T in a touched group (an untouched group h as a whole: R(h) = (Pr q(h) + Q / 2) // Q;
    a touched one R(g) = sum_{v in g} r(v)):

        dgl_h = q(h) - R(h)                                      (Q24, every group)
        dl_v  = rshr(R(g) q(v | g), 24) - r(v)                   (Q24, v in a touched group g; 0 in the others)

    With k = V (every token in T, every group touched, Qr = 0) dl and dgl are kl2_loss's and the loss differs by the
    tail term only (Pr: the teacher's rounding). Returns (loss (N,), dl (N, V), dgl (N, NG)); a target < 0: 0s."""
    NG, S, members = check_groups(groups, np.shape(logits)[-1])
    groups = np.asarray(groups, I64)
    ls = np.asarray(logits, I64)
    N, V = ls.shape
    idx, pt, lpt = (np.asarray(x, I64) for x in (idx, pt, lpt))
    qg, lqg = _soft(gl)
    qt, lqt = _soft(ls[:, members])                # (every group's: only the touched groups' are read)
    q = R.rshr(qg[..., None] * qt, RT.F_PL)        # (N, NG, S)
    rows = np.arange(N)[:, None]
    touched = np.zeros((N, NG), bool)
    touched[rows, groups[idx]] = True
    inT = np.zeros((N, V), bool)
    inT[rows, idx] = True
    ptv = np.zeros((N, V), I64)
    ptv[rows, idx] = pt
    inTm, ptm = inT[:, members], ptv[:, members]
    lqv = np.zeros((N, V), I64)
    lqv[:, members] = lqg[..., None] + lqt
    lqT = np.take_along_axis(lqv, idx, -1)
    Pr = np.maximum((1 << RT.F_PL) - pt.sum(-1), 0)
    off = touched[..., None] & ~inTm
    Qr = np.where(touched, 0, qg).sum(-1) + np.where(off, q, 0).sum(axis=(1, 2))
    Q = np.maximum(Qr, 1)
    tail = np.where(Pr > 0, R.rshr(Pr * (RT.iln(np.maximum(Pr, 1) << 6) - RT.iln(Q << 6)), 16), 0)
    lv = R.rshr(R.rshr(pt * (lpt - lqT), 16).sum(-1) + tail, 8)
    r = np.where(inTm, ptm, (Pr[:, None, None] * q + (Q[:, None, None] >> 1)) // Q[:, None, None])
    Rg = np.where(touched, r.sum(-1), (Pr[:, None] * qg + (Q[:, None] >> 1)) // Q[:, None])
    dgl = qg - Rg
    dl = np.zeros(ls.shape, I64)
    dl[:, members] = np.where(touched[..., None], R.rshr(Rg[..., None] * qt, RT.F_PL) - r, 0)
    keep = np.asarray(tgt, I64) >= 0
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


def logprobs(gl, logits, groups):
    """log p(v) Q16 (<= 0) of every token v (N, V): logprob of each v at once, the two-level loss's integers
    (-loss2 of target v: (gl_g - mg - iln(Sg)) + (l_v - mt_g - iln(St_g)), g = groups[v]). The lens's "logits" of a
    two-level model: softmax of them is p (up to the integer exp / ln's rounding), their differences are log-ratios."""
    gl, lg = np.atleast_2d(np.asarray(gl, I64)), np.atleast_2d(np.asarray(logits, I64))
    NG, S, members = check_groups(groups, lg.shape[-1])
    mg = gl.max(axis=-1, keepdims=True)
    lpg = gl - mg - RT.iln(R.iexp(gl - mg).sum(axis=-1, keepdims=True))     # (N, NG)
    out = np.empty(lg.shape, I64)
    for g in range(NG):
        s = lg[:, members[g]]
        mt = s.max(axis=-1, keepdims=True)
        out[:, members[g]] = lpg[:, g:g + 1] + s - mt - RT.iln(R.iexp(s - mt).sum(axis=-1, keepdims=True))
    return out


def scores(gl, logits, groups):
    """The two-level head's unnormalized log-scores s_v = gl_{g(v)} + l_v (N, V) Q16: log p(v) = s_v minus the two
    normalizers (the group softmax's and v's group's). Linear in the final norm's output (rows G_g + E_v), so the lens's
    linear attributions (direct logit attribution, attribution graphs) attribute s_v."""
    gl, lg = np.atleast_2d(np.asarray(gl, I64)), np.atleast_2d(np.asarray(logits, I64))
    return lg + gl[:, np.asarray(groups, I64)]
