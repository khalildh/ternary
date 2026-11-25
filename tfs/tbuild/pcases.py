"""The Python half of tfs/tbuild/pcases.tern: the training parts (reglu_block_parts, reglu_hybrid_parts) at small
shapes, the calls the tick makes."""
import numpy as np

from tern import intref_hybrid as HY
from tfs import reglu_block_parts as P
from tfs import reglu_hybrid_parts as HP
from tfs.reglu_hybrid import E_MAX, G_MAX
from tfs.reglu_block_ops import IV, Lo
from tfs.reglu_tick import amax

I32M = (1 << 31) - 1


def case_inorm(L, P_, outs):
    x = P_((2, 8), -I32M, I32M)
    g = P_((8,), -G_MAX, G_MAX)
    h = P.inorm(L, x, g, 8, amax=amax(8))
    outs += [h[k] for k in ('q', 'a', 'rms', 's', 'z', 'r', 'v')]
    dy = P_((2, 8), -I32M, I32M)
    dx, dg = P.inorm_bwd(L, x, g, dy, h, 8)
    outs += [dx, dg]


def case_softmax(L, P_, outs):
    outs.append(P.softmax_grad(L, P_((2, 5), -I32M, I32M), P_((2,), 0, 4)))


def case_lin(L, P_, outs):
    x = P_((1, 8), -I32M, I32M)
    g = P_((8,), -G_MAX, G_MAX)
    h = P.inorm(L, x, g, 8, amax=amax(8))
    W = P_((24, 8), -127, 127)
    e = P_((24,), 1, E_MAX)
    y = HP.lin(L, h['q'], h['a'], W, e, 20, HY.QKV_MAX)
    outs.append(y)
    o8, ao = HP.quant(L, y)
    outs += [o8, ao, HP.lin(L, o8, ao, P_((8, 24), -127, 127), P_((8,), 1, E_MAX), 16, I32M, res=x)]
    outs.append(HP.ternary(L, y, 2))


def case_codes(L, P_, outs):
    F = 2
    pc = P_((1, 2 * F), -HY.P_MAX, HY.P_MAX)
    c8, ac, nn = HP.codes(L, pc, F)
    xy, axy = HP.pair(L, c8, ac, F)
    xm = P_((1, 8), -I32M, I32M)
    x2 = HP.cube(L, xy, axy, P_((8, F * F), -127, 127), P_((8,), 1, E_MAX), xm, 8)
    outs += [c8, ac, nn, xy, axy, x2]
    dxy = P_((1, F * F), -I32M, I32M)
    outs.append(HP.codes_bwd(L, dxy, c8, ac, pc, nn, F))


def case_lindx(L, P_, outs):
    key = L.key(5 + (1 << 32), P_((), 0, 1 << 30))
    dY = P_((1, 24), -I32M, I32M)
    outs.append(HP.lin_dx(L, dY, P_((24,), 1, E_MAX), P_((24, 8), -127, 127), None, None, key=key))
    outs.append(HP.lin_dx(L, P_((1, 8), -I32M, I32M), P_((8,), 1, E_MAX), P_((8, 4), -127, 127), None, None,
                          cube_sqd=HY.sqd(8), key=key))


def case_sched(L, P_, outs):
    t = P_((), 0, 1 << 20)
    sc = P.sched(L, t, 20, 3)
    outs += [sc, P.scaled(L, HY.LR, sc), P.sched(L, t, 6200, 0)]


def case_srm(L, P_, outs):
    M36 = (1 << P.LIMB) - 1
    t1 = P_((), 0, 1 << 20)
    key = L.key(7 + (1000 << 32), t1)
    lr = P.scaled(L, 4294967, P.sched(L, P_((), 0, 1 << 20), 20, 3))
    lrwd = L.udiv_c(lr, HY.WD_DIV)[0]
    gmul = P_((), 0, 1 << 16)
    nst = dict(r2lo=P_((1,), 0, M36), r2hi=P_((1,), 0, M36), c=P_((), 0, 1 << 32))
    Pn, mn, en, o, _ = HP.srm_update(L, P_((1, 8), -HY.QMAX16, HY.QMAX16), P_((1, 8), -I32M, I32M), nst,
                                     P_((1, 8), -32767, 32767), lr, lrwd, gmul, None, t1, e=P_((1,), 1, E_MAX), key=key)
    outs += [Pn, mn, en, o['r2lo'], o['r2hi'], o['c'], HP.w8(L, Pn)]
    Pn, mn, _, o, _ = HP.srm_update(L, P_((1, 8), -G_MAX, G_MAX), P_((1, 8), -I32M, I32M), nst,
                                    P_((1, 8), -32767, 32767), lr, L.zeros(()), gmul, None, t1, f=16, key=key)
    outs += [Pn, mn, o['r2lo'], o['r2hi'], o['c']]


CASES = {k[5:]: v for k, v in globals().items() if k.startswith('case_')}


def build(name):
    L = Lo()
    pins, outs = [], []

    def port(s, lo, hi):
        w = L.inputs(int(np.prod(s)))
        pins.append(w)
        return IV(w.reshape(s), lo, hi)
    CASES[name](L, port, outs)
    ws = np.concatenate([np.asarray(o.w, np.int64).reshape(-1) for o in outs])
    return L.b.finish(np.concatenate(pins), ws), [(o.lo, o.hi) for o in outs]
