"""The Python half of tfs/tbuild/cases.tern: the same op calls on the Python lowering (tfs/reglu_block_ops.Lo)."""
import numpy as np

from tfs.reglu_block_ops import IV, Lo, cat, stack


def _port(L, pins, shape, lo, hi):
    n = int(np.prod(shape))
    w = L.inputs(n)
    pins.append(w)
    return IV(w.reshape(shape), lo, hi)


def case_basics(L, P, outs):
    x = P((2, 3), -100, 100)
    y = P((3,), -5, 20)
    z = P((3,), 0, 7)
    n = P((3,), -9, -1)
    outs += [L.lin((x, 1), (y, -1), (z, 3)), L.add(x, y), L.sub(y, z), L.addk(z, 5), L.mulc(x, -7), L.mul(x, y),
             L.mul(x, z), L.mul(z, x), L.mul(x, n), L.mul(n, x), L.relu(x), L.relu_terms([(x, 1), (y, -1)], 3),
             L.ge(x, 4), L.eq(z, 3), L.band(L.ge(x, 1), L.ge(y, 2), L.eq(z, 0))]
    c = L.ge(y, 0)
    outs += [L.select(c, x, y), L.maximum(x, y), L.minimum(x, z), L.clip(x, -10, 10), L.absval(x), L.sign(y),
             L.assume(x, -50, 60), L.assume(y, 0, 10), L.maxk(y, 3), L.lin((L.const(0), 1), (L.zeros((3,)), 1)),
             L.lin((L.const(5), 1), (L.const(7), -1)), L.domain()]


def case_div(L, P, outs):
    x = P((4,), 0, 100000)
    s = P((4,), -70000, 900)
    d = P((4,), 1, 37)
    outs += [L.udiv_c(x, 7)[0], L.udiv_c(x, 7)[1], L.fdiv_c(s, 13), L.shr_c(s, 5), L.rshr_c(s, 5), L.udiv(x, d)[0]]
    q, r = L.udiv(x, d, qmax=300)
    outs += [q, r, L.rdivs(s, 127), L.rdivs(s, d)]
    big = P((2,), -3000000000000000000, 3000000000000000000)
    outs += [L.fdiv_c(big, 3), L.shr_c(big, 20)]


def case_shift(L, P, outs):
    x = P((3,), -100000, 100000)
    u = P((3,), 0, 100000)
    s = P((3,), 0, 9)
    s2 = P((3,), 2, 4)
    oh = L.onehot(s2)
    vals = {2: 5, 3: -3, 4: 9}
    outs += [oh[1][1], L.pick(oh, lambda k: vals[k]), L.pow2(s), L.shr_v(x, s), L.shr_v(u, s2), L.rshr_v(x, s),
             L.shl_v(x, s2), L.bitlen(u), L.isqrt(u), L.udiv_shl(u, 7, P((3,), 3, 1000)),
             L.recip_pow2(P((3,), 5, 900), 20), L.isqrt_shl(u, 4),
             L.table(P((3,), -2, 6), [9, 4, 1, 0, 1, 4, 9, 16, 25, 36, 49], -4)]
    w = P((2,), -4000000000000000000, 4000000000000000000)
    outs.append(L.shr_v(w, P((2,), 0, 30)))


def case_prng(L, P, outs):
    ctr = P((), 0, 1000000)
    k = L.key(123456789012, ctr)
    outs.append(k)
    h = L.hash(k, np.arange(6).reshape(2, 3))
    outs += [L.hval(h), L.hlow(h, 7)]


def case_exp(L, P, outs):
    outs.append(L.iexp_neg(P((5,), 0, 3000000)))


def case_red(L, P, outs):
    x = P((3, 5), -1000, 1000)
    outs += [L.sumax(x, -1), L.sumax(x, 0), L.maxax(x, -1), L.maxax(x, 0), L.mulc(x, 3).T, x[:, 1:5:2],
             cat([L.relu(x), L.neg(x)], 0), stack([x[1], x[2]], 1)]


CASES = {k[5:]: v for k, v in globals().items() if k.startswith('case_')}


def build(name):
    """(program arrays, [(lo, hi)] of the outputs)"""
    L = Lo()
    pins, outs = [], []
    CASES[name](L, lambda s, lo, hi: _port(L, pins, s, lo, hi), outs)
    ws = np.concatenate([np.asarray(o.w, np.int64).reshape(-1) for o in outs])
    inp = np.concatenate(pins) if pins else np.empty(0, np.int64)
    return L.b.finish(inp, ws), [(o.lo, o.hi) for o in outs]
