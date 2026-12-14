"""Inference-only query execution for the fixed-memory structured graph toy.

Memory rows are restored on every reference iteration. Their K/V projections
therefore do not change. Their attention/FFN outputs cannot affect the query.
This evaluator caches those K/V values and executes the query row exactly.
"""
import numpy as np
from triadic.step_loops import H


def query_steps(tr, tok, anchor, *, depth, interval=0, transition=None, memory_updates=None):
    """Yield (logits, latent query) while retaining recurrence across tool calls.

    Only the query resets, from its own prediction, when iteration resumes.
    An optional transition(state, initial_query) runs between steps instead of resets.
    memory_updates maps zero-based steps to replacement token tables. Only
    memory rows change. The evolving query and reset phase persist.
    The caller owns actor registers, tool state and token caches separately.
    """
    if interval and transition is not None:
        raise ValueError("choose either resets or a custom transition")
    if depth < 1 or interval < 0:
        raise ValueError('invalid depth or reset interval')
    cfg = tr.cfg
    assert tr.repeat_attention and not tr.disable_later_attention
    assert cfg.NL == 1 and cfg.H == 2 and not cfg.FK
    assert not getattr(tr, 'qlevels', 0) and tr.codegate is None
    assert np.all(tr.table[..., 0] == 1 << 14) and not np.any(tr.table[..., 1])
    w = {n: tr.W8(n).copy() for n in ('E', '0.qkv', '0.o', '0.xy', '0.C')}
    e = {n: tr.e(n).copy() for n in w}
    memory = H.satc(H.embed(w['E'], e['E'], tok) + anchor)
    state = memory.reshape(cfg.B, cfg.T, cfg.D)[:, -1].copy()

    initial = state.copy()

    def project(x):
        q, a, _ = H.RT.inorm(x, tr.g('0.ga'), cfg.D0)
        return H.lin(q, a, w['0.qkv'], e['0.qkv'], 20, H.QKV_MAX)

    def project_memory(rows):
        qkv = project(rows)
        keys = H.heads(H.kv_quant(qkv[:, cfg.D:2*cfg.D], cfg), cfg).copy()
        values = H.heads(H.kv_quant(qkv[:, 2*cfg.D:], cfg), cfg).copy()
        return keys, values

    keys, values = project_memory(memory)
    for step in range(depth):
        if memory_updates is not None and step in memory_updates:
            new = H.satc(H.embed(w['E'], e['E'], memory_updates[step]) + anchor)
            keys, values = project_memory(new)
        qkv = project(state)
        q = qkv[:, :cfg.D].reshape(cfg.B, cfg.H, 1, cfg.DH)
        keys[:, :, -1] = H.kv_quant(qkv[:, cfg.D:2*cfg.D], cfg).reshape(cfg.B, cfg.H, cfg.DH)
        values[:, :, -1] = H.kv_quant(qkv[:, 2*cfg.D:], cfg).reshape(cfg.B, cfg.H, cfg.DH)
        score = H.rshr(H.mm(q, keys.transpose(0, 1, 3, 2))*H.isq(cfg.DH), 23)
        exp = H.R.iexp(score-score.max(axis=-1, keepdims=True))
        prob = H.qprobs(exp, exp.sum(axis=-1, keepdims=True), H.head_bits(cfg))
        value = H.clampc(H.rshr(H.mm(prob, values), H.head_bits(cfg)-4), H.I32MAX)
        oq, oa = H.quant(value.reshape(cfg.B, cfg.D))
        xm = H.lin(oq, oa, w['0.o'], e['0.o'], 16, H.I32MAX, res=state)
        mq, ma, _ = H.RT.inorm(xm, tr.g('0.gm'), cfg.D0)
        p = H.lin(mq, ma, w['0.xy'], e['0.xy'], 16, H.P_MAX)
        _, c8, ac, _ = H.gated_codes(p, cfg, None)
        xy, axy = H.pair(c8, ac, cfg)
        full = H.cube(xy, axy, w['0.C'], e['0.C'], xm, cfg)
        state = H.clampc(xm + H.rshr((full-xm)*tr.alpha, 16), H.I32MAX)
        fq, fa, _ = H.RT.inorm(state, tr.g('gf'), cfg.D0)
        logits = H.lin(fq, fa, w['E'], e['E'], 16, H.I32MAX)
        yield logits, state.copy()
        if transition is not None and step+1 < depth:
            state = transition(state, initial)
        if interval and (step+1) % interval == 0 and step+1 < depth:
            state = H.embed(w['E'], e['E'], logits.argmax(-1))


def query_logits(tr, tok, anchor, *, depth, interval=0):
    return np.stack([logits for logits, _ in
        query_steps(tr, tok, anchor, depth=depth, interval=interval)])
