"""Trace one weight's change in the ReGLU training circuit back to the examples that caused it (docs/reglu_learn.md,
"Tracing a weight's change").

Every value is an exact integer wire of the one program, read from its full wire bank (wires(): a plain evaluator of
the program's arrays, checked against the C executor's outputs). For a weight W[i, j] that flips at step s:

    G[i, j]  = sum_t qw[t, i] q[t, j]                     the batch's terms, one per example t (product wires)
    qw[t, i] = sign(u) (floor(127 |u| / m) + [r m < rem 2^32]),  u = rshr(dl[t, i] a_t, k)   (iqerr8w)
    dl[t, i] = p[t, i] - 2^24 [tgt_t = i]                 (the example's softmax output and class)
    u_ij     = A[i, j] (1 - gamma) + floor(G[i, j] K / 2^S)    compared with +-2^17 (level 2): the flip
    A[i, j]  = the accumulator, itself the stochastic rounding of the earlier steps' u_ij

and the exact what-if of each example: u_ij with that example's term removed from G[i, j] and every shared normalizer
(k, m, K, S) held at its value, so it is the same arithmetic the circuit does on the other terms.

Python, not tern: it reads the Python lowering's wire map (tfs/reglu_learn.py build(stages=...)).
"""
import numpy as np
from . import reglu_learn as L


def wires(net, flat):
    """Every wire of the program for one tick from state flat (Python ints, checked int64 semantics)."""
    p = net.program
    v = [int(x) for x in p['initial']]
    for w, x in zip(p['fw'].tolist(), np.asarray(flat, np.int64).tolist()):
        v[w] = x
    ow, lp, li, lc, gp, gi, gc = (p[k].tolist() for k in ('ow', 'lp', 'li', 'lc', 'gp', 'gi', 'gc'))
    for g, o in enumerate(ow):
        a = 0
        for e in range(lp[g], lp[g + 1]):
            a += lc[e] * v[li[e]]
        b = 0
        for e in range(gp[g], gp[g + 1]):
            b += gc[e] * v[gi[e]]
        y = a * b if b > 0 else 0
        if not -(1 << 63) <= y < 1 << 63:
            raise OverflowError(g)
        v[o] = y
    return v


def value(bank, stages, builder_wires):
    """Values of builder wires (numpy array of ids) in the bank; constants by their builder value."""
    remap = stages['remap']
    ids = np.asarray(builder_wires, np.int64)
    out = np.empty(ids.shape, object)
    for idx, w in np.ndenumerate(ids):
        r = remap[w]
        out[idx] = bank[r] if r >= 0 else None
    return out


def trace(d=16, T=4, steps=12, seed=0):
    cfg = L.Config(m=d, n=d, T=T)
    stages = {}
    net = L.build(cfg, stages)
    W0, batches = L.make_task(cfg, seed, steps)
    spec = L.run_spec(cfg, W0, batches)
    states, outs = L.run_circuit(net, cfg, W0, batches)
    s = next(i for i, sp in enumerate(spec) if sp['flips'])
    moved = np.argwhere(spec[s]['W_before'] != L.read(net, states[s + 1], 'W'))
    i, j = (int(x) for x in moved[0])
    bank = wires(net, states[s])
    assert np.array_equal(np.array([bank[w] for w in net.program['yw']], np.int64), outs[s]), 'wire bank != executor'
    nm = stages['named']
    g = lambda key: value(bank, stages, nm[key])  # noqa: E731
    gp, gn = nm['gterms'][0][0], nm['gterms'][1][0]
    terms = [int(a - b) for a, b in zip(value(bank, stages, gp[i, j]), value(bank, stages, gn[i, j]))]
    G = int(g('G')[i, j])
    K, S = int(g('Kv')), int(g('Sv'))
    sp = spec[s]
    assert G == int(sp['G'][i, j]) == sum(terms)
    A0 = int(sp['acc_before'][i, j])
    q = batches[s][0]
    a = batches[s][1]
    tgt = batches[s][2]
    u = int(g('u')[i, j])
    TH = 2 * L.ONE

    def u_of(Gv):
        x = Gv * K
        return A0 * (L.ONE - cfg.gamma) + max(-L.DCLAMP, min(L.DCLAMP, x >> S))
    assert u_of(G) == u
    flip_dir = int(np.sign(u)) if abs(u) > TH else 0
    examples = []
    for t in range(T):
        uo = u_of(G - terms[t])
        examples.append(dict(example=t, cls=int(tgt[t]), own_class=bool(tgt[t] == i), q_j=int(q[t, j]), a=int(a[t]),
                             dlogit=int(sp['dlogits'][t, i]), qw=int(sp['qw'][t, i]), term=terms[t],
                             u_without=uo, flips_without=abs(uo) > TH))
    necessary = [e['example'] for e in examples if not e['flips_without']]
    # the weight's history: its pressure and accumulator at every step up to the flip
    hist = []
    for r in range(s + 1):
        Gr = int(spec[r]['G'][i, j])
        hist.append(dict(step=r + 1, G=Gr, K=spec[r]['state']['K'], S=spec[r]['state']['S'],
                         acc_before=int(spec[r]['acc_before'][i, j]), acc_after=int(spec[r]['state']['acc'][i * d + j]),
                         W_after=int(spec[r]['state']['W'][i * d + j])))
    return dict(config=dict(d=d, T=T, seed=seed), step=s + 1, weight=[i, j], W_before=int(sp['W_before'][i, j]),
                W_after=int(spec[s]['state']['W'][i * d + j]), G=G, terms=terms, K=K, S=S, acc_before=A0, u=u,
                threshold=TH, direction=flip_dir, examples=examples, necessary=necessary, history=hist,
                wire_bank_checked=True)
