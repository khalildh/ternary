"""tlower (tfs/tbuild/tlower.tern): tern programs compiled into one ReGLU tick, run on the C executor with addressed
memory (tfs/reglu_mem.c) in lockstep with the tern interpreter's run of the same source (docs/tern_to_reglu.md)."""
import random

import numpy as np

import pytest

from tern import intref as _intref
from tfs.tbuild import harness, tlower_exec as X

WALK = 'tfs/tbuild/prog_prng_walk.tern'
WALK_P = [('seed', (0, 10**12)), ('thr', (0, 256)), ('want', (0, 160)), ('n', (0, 40)),
          ('tbl', ('@', 8, 0, 2**32 - 1))]
SUM = 'tfs/tbuild/prog_sum_until.tern'
SUM_P = [('n', (0, 16)), ('cap', (0, 99000)), ('xs', ('@', 17, 0, 1000))]


@pytest.fixture(scope='module')
def walk(tmp_path_factory):
    return X.compile_tick(WALK, 'walk', WALK_P, tmp_path_factory.mktemp('walk'))


def test_walk_lockstep(walk):
    """the PRNG walk: every tick's state equals the interpreter's, the pass count is data (want or n ends it)."""
    rng = random.Random(5)
    passes = set()
    for _ in range(10):
        args = dict(seed=rng.randrange(10**12), thr=rng.randrange(257), want=rng.choice([rng.randrange(12), 160]),
                    n=rng.randrange(41))
        r = X.lockstep(walk, args, {'tbl': [rng.randrange(2**32) for _ in range(8)]})
        passes.add(r['passes'])
    assert len(passes) > 3


def test_walk_edges(walk):
    mem = {'tbl': [2**32 - 1] * 8}
    for args in [dict(seed=0, thr=0, want=0, n=0), dict(seed=10**12, thr=256, want=160, n=40),
                 dict(seed=10**12, thr=256, want=3, n=40), dict(seed=1, thr=0, want=160, n=40)]:
        X.lockstep(walk, args, mem)


def test_walk_interpreted_build_equal(walk, tmp_path):
    """the build interpreted gives the same program arrays as ternc's."""
    p = X.compile_tick(WALK, 'walk', WALK_P, tmp_path, compiled=False)
    assert harness.digest(p) == harness.digest(walk)


def test_corrupted_program_fails(walk):
    """the lockstep is sensitive: one flipped edge sign in the middle of the program is caught."""
    import copy
    bad = copy.copy(walk)
    bad['lc'] = walk['lc'].copy()
    bad['lc'][len(bad['lc']) // 2] *= -1
    args = dict(seed=12345, thr=100, want=160, n=12)
    with pytest.raises((AssertionError, ArithmeticError)):
        X.lockstep(bad, args, {'tbl': list(range(8))})


def test_budget_faults(walk):
    with pytest.raises(RuntimeError, match='budget'):
        X.run_ticks(walk, dict(seed=1, thr=0, want=160, n=30), {'tbl': [0] * 8}, max_ticks=10)


def test_sum_until(tmp_path):
    p = X.compile_tick(SUM, 'sum_until', SUM_P, tmp_path)
    rng = random.Random(2)
    for _ in range(12):
        args = dict(n=rng.randrange(17), cap=rng.choice([rng.randrange(99001), rng.randrange(300)]))
        X.lockstep(p, args, {'xs': [rng.randrange(1001) for _ in range(17)]})


def test_cmp_hand_built(tmp_path):
    """the plain-tern PRNG compiles within 5% of ops.tern's hand-built gates (lowbias32, prng_key, a draw, mulmod)."""
    out = harness.run_tern('tfs/tbuild/tlower_cmp.tern', [tmp_path], compiled=True)
    rows = [ln.split() for ln in out.strip().splitlines()[1:]]
    assert len(rows) == 4
    for name, g, _e, h, _f in rows:
        assert int(g) <= 1.05 * int(h), (name, g, h)


@pytest.mark.parametrize('src,msg', [
    ('fn f(x) {\n    let i = 0\n    let y = 0\n    while i < 3 {\n        invariant 0 <= i & i <= 3\n'
     '        invariant 0 <= y & y <= 5\n        decreases 3 - i\n        i = i + 1\n        y = x * x * x * x\n'
     '    }\n    return y\n}\n', 'beyond 2\\^62|passes 3'),
    ('fn f(n, t) {\n    let i = 0\n    while i < n {\n        invariant 0 <= i & i <= 8\n        decreases n - i\n'
     '        i = i + 1\n        let y = t[i]\n    }\n    return i\n}\n', 'computed in this pass'),
    ('fn f(n) {\n    let i = 0\n    let s = 0\n    while i < n {\n        invariant 0 <= i & i <= 8\n'
     '        decreases n - i\n        s = s + i\n        i = i + 1\n    }\n    return s\n}\n', 'needs a domain'),
])
def test_refusals(tmp_path, src, msg):
    f = tmp_path / 'r.tern'
    f.write_text(src)
    params = [('x', (0, 2**20))] if 'f(x)' in src else [('n', (0, 8)), ('t', ('@', 9, 0, 5))] if 't[i]' in src \
        else [('n', (0, 8))]
    with pytest.raises(RuntimeError, match=msg):
        X.compile_tick(f, 'f', params, tmp_path / 'out')


# ---- phase 2: tensor intrinsics, each against the interpreter -----------------------------------------------------

OPS = 'tfs/tbuild/prog_tensor_ops.tern'


def T_(dt, shape, lo=None, hi=None):
    return ('T', dt, shape) if lo is None else ('T', dt, shape, lo, hi)


TCASES = {
    'add': [('a', T_('int8', [3, 4])), ('b', T_('int8', [4]))],
    'subk': [('a', T_('int8', [6]))],
    'mul': [('a', T_('int16', [3, 3])), ('b', T_('int16', [3, 3]))],
    'mulk': [('a', T_('int32', [5]))],
    'neg': [('a', T_('int8', [6]))],
    'tabs': [('a', T_('int8', [6]))],
    'tsign': [('a', T_('int16', [6]))],
    'tmin2': [('a', T_('int16', [2, 3])), ('b', T_('int16', [3]))],
    'tmaxk': [('a', T_('int32', [6]))],
    'tclamp': [('a', T_('int8', [6]))],
    'fdivk': [('a', T_('int32', [6]))],
    'fdivn': [('a', T_('int8', [6]))],
    'fdivt': [('a', T_('int32', [5], 0, 10**6)), ('b', T_('int32', [5], 1, 300))],
    'rshrk': [('a', T_('int64', [6], -10**12, 10**12))],
    'rshrt': [('a', T_('int32', [5])), ('s', T_('int32', [5], 0, 20))],
    'shlk': [('a', T_('int16', [6]))],
    'shlt': [('a', T_('int64', [5], -10**6, 10**6)), ('s', T_('int64', [5], 0, 9))],
    'tisqrt': [('a', T_('int64', [5], 0, 10**12))],
    'tbitlen': [('a', T_('int32', [6]))],
    'tiexp': [('a', T_('int64', [6], -3_000_000, 0))],
    'tlt': [('a', T_('int16', [2, 3])), ('b', T_('int16', [2, 3]))],
    'teq': [('a', T_('int8', [6], -5, 5))],
    'tge': [('a', T_('int8', [6]))],
    'twhere': [('a', T_('int16', [6]))],
    'tcast': [('a', T_('int32', [6]))],
    'tsum2': [('a', T_('int16', [4, 5]))],
    'tsum1': [('a', T_('int32', [5]))],
    'tmax2': [('a', T_('int16', [3, 5]))],
    'tmin2r': [('a', T_('int8', [3, 5]))],
    'mm': [('a', T_('int8', [3, 4])), ('w', T_('trit', [4, 2]))],
    'mv': [('a', T_('int16', [3, 4])), ('v', T_('int16', [4]))],
    'vv': [('u', T_('int32', [4])), ('v', T_('int8', [4]))],
    'takec': [('i', T_('int64', [5], 0, 7))],
    'takew': [('t', T_('int16', [6, 3])), ('i', T_('int64', [4], 0, 5))],
    'trand': [('c', (0, 2**32 - 1))],
    'views': [('a', T_('int16', [3, 4]))],
    'elem': [('a', T_('int32', [3, 4], -10**6, 10**6))],
    'softmax': [('x', T_('int64', [5], -10**5, 10**5))],
    'sdiv': [('a', (-10**6, 10**6))],
    'sfdiv': [('a', (-10**6, 10**6))],
    'qerr8q': [('e', T_('int32', [2, 3], -10**6, 10**6)), ('seed', ('K', 12345)), ('ctr', ('K', 7))],
}

DRANGE = {'trit': (-1, 1), 'int8': (-128, 127), 'int16': (-32768, 32767), 'int32': (-2**31, 2**31 - 1)}


def _draws(params, rng, n=40):
    """random arguments, plus all-low and all-high corners"""
    out = []
    for k in range(n + 2):
        a = {}
        for name, p in params:
            if p[0] == 'T':
                lo, hi = (p[3], p[4]) if len(p) > 3 else DRANGE[p[1]]
                if isinstance(hi, str):                         # 'p72': 2^72 - 1 (an int128 bound)
                    hi = 2**int(hi[1:]) - 1
                size = int(np.prod(p[2]))
                if k == 0:
                    v = [lo] * size
                elif k == 1:
                    v = [hi] * size
                else:
                    v = [rng.choice([lo, hi, min(max(0, lo), hi), rng.randint(lo, hi),
                                     rng.randint(max(lo, min(-9, hi)), min(hi, max(9, lo)))]) for _ in range(size)]
                a[name] = np.array(v, object if p[1] == 'int128' else np.int64).reshape(p[2])
            elif p[0] not in ('K', 'C'):
                small = rng.randint(max(p[0], min(-20, p[1])), min(p[1], max(20, p[0])))
                a[name] = [p[0], p[1], rng.choice([small, rng.randint(p[0], p[1])])][min(k, 2)]
        out.append(a)
    return out


@pytest.mark.parametrize('name', sorted(TCASES))
def test_tensor_intrinsic(name, tmp_path):
    p = X.compile_tick(OPS, name, TCASES[name], tmp_path, fn=True)
    X.fn_lockstep(p, _draws(TCASES[name], random.Random(name)))


def test_tensor_sizes(tmp_path):
    """each intrinsic's gates within 2% of the hand-built lo.tern calls (tfs/tbuild/tlower_tcmp.tern)."""
    out = harness.run_tern('tfs/tbuild/tlower_tcmp.tern', [tmp_path], compiled=True)
    rows = [ln.split() for ln in out.strip().splitlines()[1:]]
    assert len(rows) >= 30
    for name, g, _e, h, _f in rows:
        assert int(g) <= 1.02 * int(h), (name, g, h)


def test_trainer_bound_refused(tmp_path):
    """qerr8 at the full int32 error range forms r * m up to 2^63: the build refuses it (it never wraps silently)."""
    with pytest.raises(RuntimeError, match='passes 3 \\* 2\\^61'):
        X.compile_tick(OPS, 'qerr8q', [('e', T_('int32', [2, 3])), ('seed', ('K', 1)), ('ctr', ('K', 7))], tmp_path,
                       fn=True)


# ---- phase 3: memory writes, block reads, the unit form ------------------------------------------------------------

ROWS_P = [('P', ('@T', 24, -10**6, 10**6)), ('G', ('@T', 24, -1000, 1000)), ('S', ('@T', 7, 0, 4 * 10**6)),
          ('damp', (0, 50))]


def test_rows_memory(tmp_path):
    """two sweeps of counters over rows in memory: block reads, a block write and an element write with enables,
    every tick's state and memory equal to the interpreter's"""
    p = X.compile_tick('tfs/tbuild/prog_rows.tern', 'rows', ROWS_P, tmp_path)
    rng = random.Random(3)
    for _ in range(6):
        mem = {'P': [rng.randint(-10**6, 10**6) for _ in range(24)], 'G': [rng.randint(-1000, 1000) for _ in range(24)],
               'S': [rng.randint(0, 4 * 10**6) for _ in range(6)] + [0]}
        r = X.lockstep(p, {'damp': rng.randint(0, 50)}, mem)
        assert r['passes'] == 12


SHAPES = [((5, 8, 2, 2, 2, 4, 2, 3), 1, 2, 1), ((6, 8, 3, 4, 2, 1, 2, 4), None, 3, 2)]


@pytest.mark.parametrize('entry', ['decode', 'decode_v1'])
@pytest.mark.parametrize('case', SHAPES, ids=lambda c: '-'.join(map(str, c[0])))
def test_decode_all_ticks(case, entry, tmp_path):
    """the S unit's decode in tern (prog_decode.tern): every tick of a step equal to the interpreter and to
    tfs/reglu_tick_ref.decode (each unit's enable and fields, 0 when off)"""
    from tern import intref_hybrid as HY
    from tfs import reglu_tick_ref as TR
    shape, lat, kw, kc = case
    sh = TR.Shape(HY.Cfg(*shape), latent=lat, kw=kw, kc=kc)
    K = dict(T=sh.T, NL=sh.NL, B=sh.B, FB=sh.FB, DW=sh.DW, Us=sh.Us)
    p = X.compile_tick('tfs/tbuild/prog_decode.tern', entry, [('tau', (0, sh.ticks - 1))] +
                       [(k, ('K', v)) for k, v in K.items()], tmp_path, fn=True)
    got = X.fn_lockstep(p, [dict(tau=t) for t in range(sh.ticks)])
    for t, g in enumerate(got):
        d = TR.decode(sh, t)
        F, H, Bd, D, U = (d.get(u) for u in ('F', 'H', 'B', 'DW', 'U'))
        want = ([1, F['i'], F['pos'], F['l']] if F else [0] * 4) + ([1, H['i']] if H else [0, 0]) + \
               ([1, Bd['i'], Bd['pos'], Bd['l']] if Bd else [0] * 4) + ([1, D['i'], D['l']] if D else [0] * 3) + \
               ([1, U['sweep'], U['u']] if U else [0] * 3)
        assert g == want, (t, g, want)


def _srm_tail_ref(P, g, K, S, L, lrwd, h, m, e):
    """tfs/reglu_tick_ref.srm_row from z on (a matrix row: not a gain)"""
    from tern import intref_hybrid as HY, intref_params as PR
    P, g, h, m = (np.asarray(x, np.int64) for x in (P, g, h, m))
    z = PR.sat32((g * K) >> S)
    zq = np.clip((z + 16) >> 5, -32767, 32767)
    m2 = np.clip(m + ((zq - m + ((h >> 16) & 7)) >> 3), -32767, 32767)
    v = (P << 16) - ((m2 * L) >> 11) - ((P * lrwd) >> 16)
    qmax = HY.QMAX16
    up = np.abs(v).max() > (qmax << 16)
    Pn = (v + (h & 0x1FFFF)) >> 17 if up else (v + (h & 0xFFFF)) >> 16
    e = e << 1 if up else e
    pmax = np.abs(Pn).max()
    if not up and 0 < pmax < qmax // 4 + 1 and e > 1:
        Pn, e = Pn << 1, e >> 1
    return [int(x) for x in np.clip(Pn, -qmax, qmax)] + [int(x) for x in m2] + [int(e)]


def test_srm_row(tmp_path):
    """the U unit's row rule after the normalizer (prog_srm.tern, the tern trainer's formulas): the circuit equals
    the interpreter, and the interpreter equals tfs/reglu_tick_ref.srm_row, on random rows incl. the halving and
    doubling paths"""
    n = 8
    params = [('P', T_('int64', [n], -32512, 32512)), ('g', T_('int64', [n], -(2**31 - 1), 2**31 - 1)),
              ('k', (0, 2**31 - 1)), ('s', (0, 62)), ('L', (0, 2**31 - 1)), ('lrwd', (0, 2**16)),
              ('h', T_('int64', [n], 0, 2**32 - 1)), ('m0', T_('int64', [n], -32767, 32767)), ('e', (1, 2**40))]
    p = X.compile_tick('tfs/tbuild/prog_srm.tern', 'srm_row', params, tmp_path, fn=True)
    rng = random.Random(4)
    cases = []
    for _ in range(80):
        S = rng.choice([0, rng.randint(1, 62), rng.randint(20, 40)])
        gl = rng.choice([2**31 - 1, 2**10, 2**20, 2**28])
        a = dict(P=[rng.randint(-32512, 32512) for _ in range(n)], g=[rng.randint(-gl, gl) for _ in range(n)],
                 k=0 if S == 0 else rng.randint(0, 2**31 - 1), s=S,
                 L=rng.choice([rng.randint(0, 2**31 - 1), rng.randint(0, 2**16)]), lrwd=rng.randint(0, 2**16),
                 h=[rng.randint(0, 2**32 - 1) for _ in range(n)], m0=[rng.randint(-32767, 32767) for _ in range(n)],
                 e=rng.choice([1, 2, rng.randint(1, 2**40)]))
        if rng.random() < 0.3:
            a['P'] = [rng.randint(-8000, 8000) for _ in range(n)]
        cases.append(a)
    got = X.fn_lockstep(p, cases)
    for a, g in zip(cases, got):
        assert g == _srm_tail_ref(a['P'], a['g'], a['k'], a['s'], a['L'], a['lrwd'], a['h'], a['m0'], a['e']), a


def test_unit_sizes(tmp_path):
    """decode, the srm row, the normalizer and the whole U row within 20% of tick.tern's hand-built gates
    (tfs/tbuild/tlower_ucmp.tern)"""
    out = harness.run_tern('tfs/tbuild/tlower_ucmp.tern', [tmp_path, 3, 2, 2, 19, 12, 39, 8], compiled=True,
                           env={'TERN_PATH': 'examples'})
    rows = [ln.split() for ln in out.strip().splitlines()[1:]]
    assert [r[0] for r in rows] == ['decode', 'decode_v1', 'srm_row', 'normalizer', 'U_row', 'normalizer_as_written',
                                    'U_row_as_written', 'int16_rule', 'hashes']
    for name, g, _e, h, _f in rows:
        assert int(g) <= 1.2 * int(h), (name, g, h)


# ---- the U unit's normalizer: int128 as bit vectors ----------------------------------------------------------------

NORM_P = [('G', T_('int64', [1, 8], -(2**31 - 1), 2**31 - 1)), ('r2', ('T', 'int128', [1], 0, 'p72')),
          ('c', (0, 2**32 - 2**25))]


def _norm_env():
    import os
    return dict(os.environ, TERN_PATH='examples')


def _norm_cases(rng, k):
    out = []
    for _ in range(k):
        gl = rng.choice([2**31 - 1, 2**20, 2**8, 1, 0])
        out.append(dict(G=np.array([[rng.randint(-gl, gl) for _ in range(8)]]),
                        r2=[rng.choice([0, rng.randint(0, 2**72 - 1), rng.randint(0, 2**40), rng.randint(0, 2**60)])],
                        c=rng.choice([0, 2**32 - 2**25, rng.randint(0, 2**32 - 2**25)])))
    return out


def test_normalizer(tmp_path):
    """examples/int_params.tern's mean square and fold (as written) and mult in its int128 form, compiled with the
    int128 values as bit vectors: the circuit equals the interpreter, and both equal intref_params.Normalizer"""
    from tern import intref_params as PR
    p = X.compile_tick('tfs/tbuild/prog_norm.tern', 'normalizer_b', NORM_P, tmp_path, fn=True, env=_norm_env())
    cases = _norm_cases(random.Random(6), 60)
    got = X.fn_lockstep(p, cases)
    for a, g in zip(cases, got):
        nz = PR.Normalizer(1)
        nz.r2, nz.c = [a['r2'][0]], a['c']
        nz.fold(nz.msq(np.asarray(a['G'], np.int64)))
        (K, S), = nz.mult(1 << 16)
        assert [int(x) for x in g] == [K, S, nz.r2[0], nz.c], a


def _norm_ref(a):
    from tern import intref_params as PR
    nz = PR.Normalizer(1)
    nz.r2, nz.c = [a['r2'][0]], a['c']
    nz.fold(nz.msq(np.asarray(a['G'], np.int64)))
    (K, S), = nz.mult(1 << 16)
    return [K, S, nz.r2[0], nz.c]


def _norm_cases_wide(rng, k):
    """r2 log-uniform over [0, 2^72): every bit length, so rms crosses 2^32 (mult's j > 0 and j <= 0) and its
    powers of two; plus the edges"""
    out = _norm_cases(rng, k)
    for a in out:
        b = rng.randint(0, 72)
        a['r2'] = [rng.choice([rng.randint(0, 2**b), 2**b, max(2**b - 1, 0)])]
    out.append(dict(G=np.zeros((1, 8), np.int64), r2=[0], c=0))
    out.append(dict(G=np.full((1, 8), 2**31 - 1, np.int64), r2=[2**72 - 1], c=2**32 - 2**25))
    out.append(dict(G=np.full((1, 8), -(2**31 - 1), np.int64), r2=[2**72 - 1], c=0))
    return out


def test_mult_as_written(tmp_path):
    """int_params.mult as written (its int64 branch: q 2^j, 2^62 - q r1, r1 2^-j bounded by case splits on j):
    the circuit equals the interpreter and intref_params.Normalizer, and equals the int128 form (normalizer_b)"""
    p = X.compile_tick('tfs/tbuild/prog_norm.tern', 'normalizer', NORM_P, tmp_path / 'a', fn=True, env=_norm_env())
    pb = X.compile_tick('tfs/tbuild/prog_norm.tern', 'normalizer_b', NORM_P, tmp_path / 'b', fn=True,
                        env=_norm_env())
    cases = _norm_cases_wide(random.Random(8), 80)
    got = X.fn_lockstep(p, cases)
    gotb = X.fn_lockstep(pb, cases)
    for a, g, gb in zip(cases, got, gotb):
        assert [int(x) for x in g] == _norm_ref(a) == [int(x) for x in gb], a


def test_iln_as_written(tmp_path):
    """examples/int_tensor.tern's iln, unchanged, over its whole domain 0 < S < 2^62 (the mantissa's shift
    S 2^(30 - k) and the polynomial's products bounded by case splits on k = bitlen(S) - 1): equal to the interpreter
    and to intref_train.iln"""
    from tern import intref_train as RT
    n = 4
    p = X.compile_tick('examples/int_tensor.tern', 'iln', [('S', T_('int64', [n], 1, 2**62 - 1))], tmp_path, fn=True)
    rng = random.Random(9)
    cases = []
    for _ in range(60):
        v = []
        for _ in range(n):
            b = rng.randint(1, 62)
            v.append(rng.choice([rng.randint(2**(b - 1), 2**b - 1), 2**(b - 1), 2**b - 1]))
        cases.append(dict(S=np.array(v, np.int64)))
    cases.append(dict(S=np.array([1, 2**62 - 1, 2**30, 2**30 - 1], np.int64)))
    got = X.fn_lockstep(p, cases)
    for a, g in zip(cases, got):
        assert [int(x) for x in g] == [int(x) for x in RT.iln(a['S'])], a


@pytest.mark.parametrize('src,msg', [
    ('fn f(x) {\n    return x * x * x * x\n}\n', 'no small-range variable'),
    ('fn f(x) {\n    let k = bitlen(x) - 1\n    let m = tmax(x)\n    return shl(x, 61 - k) + m\n}\n', 'across them'),
])
def test_case_split_refusals(tmp_path, src, msg):
    """a product past 2^62 with nothing to split on is refused; so is a split over code that mixes elements"""
    f = tmp_path / 'r.tern'
    f.write_text(src)
    with pytest.raises(RuntimeError, match=msg):
        X.compile_tick(f, 'f', [('x', T_('int64', [3], 1, 2**20))], tmp_path / 'out', fn=True)


def test_mult_b_equals_mult():
    """the interpreter: prog_norm.tern's normalizer_b (mult in its int128 form) equals normalizer (int_params.mult
    as written) on the same inputs"""
    import subprocess
    import sys
    cases = _norm_cases(random.Random(7), 40)
    src = (harness.ROOT / 'tfs/tbuild/prog_norm.tern').read_text() + '\n'
    p = {'params': NORM_P}
    for a in cases:
        args = ', '.join(X._tern_value(n, q, a[n]) for n, q in NORM_P)
        src += f'print(normalizer({args}) == normalizer_b({args}), normalizer_b({args}))\n'
    f = harness.ROOT / 'build' / 'tlower_mult_eq.tern'
    f.parent.mkdir(exist_ok=True)
    f.write_text(src)
    r = subprocess.run([sys.executable, '-m', 'tern', str(f)], cwd=harness.ROOT, capture_output=True, text=True,
                       env=dict(_norm_env(), TERN_PATH=f'{harness.ROOT}/examples:{harness.ROOT}/tfs/tbuild'))
    assert r.returncode == 0, r.stderr[-2000:]
    lines = r.stdout.strip().splitlines()
    assert len(lines) == len(cases) and all(ln.startswith('true') for ln in lines), lines[:3]


TRAINER = [  # (file, function, params): trainer functions that compile unchanged, at their callers' bounds
    ('examples/int_tensor.tern', 'rdivs', [('a', T_('int64', [4], -10**9, 10**9)), ('b', (1, 1000))]),
    ('examples/int_tensor.tern', 'sat32', [('x', T_('int64', [2, 3], -2**62, 2**62))]),
    ('examples/int_tensor.tern', 'pow2t', [('s', T_('int64', [4], 0, 62))]),
    ('examples/int_params.tern', 'fdiv', [('a', (0, 2**32)), ('b', ('K', 128))]),
    ('examples/int_tensor.tern', 'arange', [('n', ('K', 5))]),
    ('examples/int_tensor.tern', 'col', [('v', T_('int64', [3], -10**6, 10**6))]),
    ('examples/int_tensor.tern', 'pow2', [('k', ('K', 7))]),
    ('examples/int_tensor.tern', 'ibitlen', [('a', (0, 10**6))]),
    ('examples/int_tensor.tern', 'wide', [('q', T_('int8', [2, 3]))]),
    ('examples/int_tensor.tern', 'fits', [('t', T_('int64', [4], -1000, 1000)), ('lo', ('K', -1000)), ('hi', ('K', 1000)),
                                          ('what', ('K', 0))]),
    ('examples/int_params.tern', 'rule_cfg', []),
    ('examples/int_params.tern', 'set_rule', [('r', (0, 1)), ('b1', (0, 65536)), ('b2', (0, 65536))]),
    ('examples/int_tensor.tern', 'satc', [('v', T_('int64', [2, 3], -2**34, 2**34))]),
    ('examples/int_tensor.tern', 'addc', [('a', T_('int32', [2, 3])), ('b', T_('int32', [2, 3]))]),
    ('examples/int_tensor.tern', 'sat_count', []),
    ('examples/int_tensor.tern', 'silu_bwd', [('x', T_('int16', [2, 4], -8, 8)), ('dy', T_('int32', [2, 4])),
                                              ('dtable', T_('int16', [65536]))]),
    ('examples/int_tensor.tern', 'mul_bwd', [('a', T_('int16', [2, 4])), ('b', T_('int16', [2, 4])),
                                             ('dy', T_('int32', [2, 4])), ('fa', ('K', 11)), ('fb', ('K', 11))]),
    ('examples/int_tensor.tern', 'err_rescale', [('acc', T_('int32', [2, 3], -16256, 16256)),
                                                 ('m', T_('int64', [2], 0, 2**31 - 1)), ('ws', (1, 2**24))]),
    ('examples/int_tensor.tern', 'inorm', [('x', T_('int32', [3, 8])), ('g', T_('int64', [8], 0, 2**18))]),
    ('examples/int_tensor.tern', 'qerr8', [('e', T_('int32', [3, 4], -(2**31 - 1), 2**31 - 1)), ('seed', ('K', 12345)),
                                           ('ctr', (0, 2**32 - 1))]),
    ('examples/int_tensor.tern', 'qerr8w', [('e', T_('int32', [3, 4], -(2**31 - 1), 2**31 - 1)),
                                            ('a', T_('int64', [3], 0, 2**31 - 1)), ('seed', ('K', 12345)),
                                            ('ctr', (0, 2**32 - 1))]),
    ('examples/int_tensor.tern', 'qerr3', [('e', T_('int32', [3, 4], -(2**31 - 1), 2**31 - 1)),
                                           ('a', T_('int64', [3], 0, 2**31 - 1)), ('seed', ('K', 12345)),
                                           ('ctr', (0, 2**32 - 1))]),
    ('examples/int_params.tern', 'finish16', [('v', T_('int64', [2, 8], -2**32, 2**32)),
                                              ('h', T_('int64', [2, 8], 0, 2**32 - 1)),
                                              ('e', T_('int64', [2], 1, 2**39 - 1))]),
]


@pytest.mark.parametrize('case', TRAINER, ids=lambda c: c[1])
def test_trainer_unchanged(case, tmp_path):
    """the trainer's own tern functions, unchanged, equal to the interpreter (value and the module-global saturation
    counter SAT, a register: satc / addc / silu_bwd / mul_bwd / err_rescale count into it, sat_count reads and resets
    it; finish16: data-dependent ifs over tensor maxima, a panic as a dom check, trit-tensor &)"""
    src, fn, params = case
    p = X.compile_tick(src, fn, params, tmp_path, fn=True)
    X.fn_lockstep(p, _draws(params, random.Random(fn)))


def test_global_counter_ticks(tmp_path):
    """a module-global array written through a called function under a condition, in a loop of passes: its
    registers equal the interpreter's array at every tick"""
    p = X.compile_tick('tfs/tbuild/prog_count.tern', 'run', [('n', (0, 8)), ('t', (0, 100)),
                                                             ('xs', ('@T', 9, 0, 100))], tmp_path)
    rng = random.Random(10)
    for _ in range(6):
        X.lockstep(p, dict(n=rng.randint(0, 8), t=rng.randint(0, 100)), {'xs': [rng.randint(0, 100) for _ in range(9)]})


ROPE = ('rt', T_('int64', [2, 2, 2], -16384, 16384))
WRAPPED = {  # the trainer's record-taking functions, through tfs/tbuild/trainer_wrap.tern's entries
    'w_bitlinear16': [('w', T_('trit', [6, 8])), ('scale', (1, 2**16)), ('shift', ('K', 16)), ('q', T_('int8', [2, 8])),
                      ('a', T_('int64', [2], 0, 2**31 - 1))],
    'w_residual': [('x', T_('int32', [2, 6])), ('w', T_('trit', [6, 8])), ('scale', (1, 2**16)), ('shift', ('K', 16)),
                   ('q', T_('int8', [2, 8])), ('a', T_('int64', [2], 0, 2**31 - 1))],
    'w_lin_bwd': [('w', T_('trit', [6, 8])), ('scale', ('K', 100)), ('shift', ('K', 16)), ('dy', T_('int32', [2, 6])),
                  ('q', T_('int8', [2, 8])), ('a', T_('int64', [2], 0, 2**31 - 1)), ('seed', ('K', 5)), ('ctr', (0, 1000))],
    'w_norm_sr': [('x', T_('int32', [2, 8])), ('q', T_('int8', [2, 8])), ('a', T_('int64', [2], 0, 2**31 - 1)),
                  ('rms', T_('int64', [2], 1, 2**32)), ('s', T_('int64', [2], 0, 8)), ('r', T_('int64', [2], 1, 2**31))],
    'w_rope': [('x', T_('int16', [4, 8])), ('B', ('K', 2)), ('T', ('K', 2)), ('H', ('K', 2)), ('D', ('K', 8)), ROPE],
    'w_rope_bwd': [('dy', T_('int32', [4, 8])), ('B', ('K', 2)), ('T', ('K', 2)), ('H', ('K', 2)), ('D', ('K', 8)), ROPE],
    'w_attend': [('q', T_('int16', [4, 8])), ('k', T_('int16', [4, 8])), ('v', T_('int16', [4, 8])), ('B', ('K', 2)),
                 ('T', ('K', 2)), ('H', ('K', 2)), ('D', ('K', 8)), ROPE],
    'w_loss': [('lg', T_('int32', [4, 5])), ('tgt', T_('int64', [4], 0, 4)), ('B', ('K', 2)), ('T', ('K', 2)),
               ('rt', T_('int64', [2, 1, 2], -16384, 16384))],
    'w_embed': [('E8', T_('int8', [5, 8])), ('ES', T_('int64', [5], 0, 2**32 - 1)), ('tok', T_('int64', [3], 0, 4))],
    'w_head': [('E8', T_('int8', [5, 8])), ('ES', T_('int64', [5], 0, 2**32 - 1)), ('q', T_('int8', [3, 8])),
               ('a', T_('int64', [3], 0, 2**28))],
    'w_silu': [('st', T_('int16', [65536])), ('gate', T_('int16', [2, 4], -8, 8))],
    'w_glu_bwd': [('st', T_('int16', [65536])), ('gate', T_('int16', [2, 4], -8, 8)), ('up', T_('int16', [2, 4])),
                  ('dy', T_('int32', [2, 4])), ('dtable', T_('int16', [65536]))],
    'w_head_bwd': [('E8', T_('int8', [5, 8])), ('ES', T_('int64', [5], 0, 2**32 - 1)), ('q', T_('int8', [3, 8])),
                   ('a', T_('int64', [3], 0, 2**31 - 1)), ('dl', T_('int32', [3, 5], -2**24, 2**24))],
    'w_idot24': [('a', T_('int32', [4, 8])), ('b', T_('int32', [4, 8]))],
    'w_idot16': [('a', T_('int32', [4, 8])), ('b', T_('int32', [4, 8]))],
    'w_dot_into': [('a', T_('int32', [4, 8])), ('b', T_('int32', [4, 8]))],
    'w_dot16_into': [('a', T_('int32', [4, 8])), ('b', T_('int16', [4, 8]))],
    'w_unheads': [('y', T_('int64', [2, 2, 2, 4], -2**40, 2**40)), ('B', ('K', 2)), ('T', ('K', 2)), ('H', ('K', 2)),
                  ('D', ('K', 8)), ROPE],
    # as written, through "a term <= its sum of terms >= 0": norm_bwd's |x_i >> s| <= sqrt(sum of squares) (r from
    # x: the GPU norm's h, without s and r), attn_bwd's probabilities <= 2^15 (exp <= its row sum)
    'w_norm_bwd': [('x', T_('int32', [2, 8])), ('g', T_('int64', [8], 0, 2**18)), ('dy', T_('int32', [2, 8])),
                   ('q', T_('int8', [2, 8])), ('a', T_('int64', [2], 0, 2**31 - 1)), ('rms', T_('int64', [2], 1, 2**32))],
    'w_attn_bwd': [('q', T_('int16', [4, 8])), ('k', T_('int16', [4, 8])), ('v', T_('int16', [4, 8])),
                   ('dO', T_('int32', [4, 8])), ('B', ('K', 2)), ('T', ('K', 2)), ('H', ('K', 2)), ('D', ('K', 8)), ROPE],
}
SUM_RULE = {'w_norm_bwd', 'w_attn_bwd'}
# the builtin model (load_imodel) as a record of its fields made from tensors (trainer_wrap.tern's WModel: one layer,
# D 8, 2 heads, FFN 8): the model-object functions, and the forward pieces on it (the SiLU table a constant, as the
# model's is: its lookups are tables)
MW = [('norm', T_('int64', [8], 0, 2**18)), ('silu', T_('int64', [16], -32768, 32767)),
      ('rope', T_('int64', [8], -16384, 16384)), ('H', ('K', 2)), ('an', T_('int64', [8], 0, 2**18)),
      ('wq', T_('trit', [8, 8])), ('wk', T_('trit', [8, 8])), ('wv', T_('trit', [8, 8])), ('wo', T_('trit', [8, 8])),
      ('asub', T_('int64', [8], 0, 2**18)), ('mn', T_('int64', [8], 0, 2**18)), ('wg', T_('trit', [8, 8])),
      ('wu', T_('trit', [8, 8])), ('wd', T_('trit', [8, 8])), ('msub', T_('int64', [8], 0, 2**18)), ('sc', (1, 2**16))]
_SILU = ('silu', ('C', 'int64', [65536], [int(v) for v in _intref.tables(4)[1]]))
MWC = [x if x[0] != 'silu' else _SILU for x in MW]
EQ = [('eq', T_('int64', [40], -127, 127)), ('es', T_('int64', [5], 0, 2**32 - 1))]
ET = [('E8', T_('int8', [5, 8])), ('ES', T_('int64', [5], 0, 2**32 - 1))]
TOK = [('tok', T_('int64', [4], 0, 4)), ('B', ('K', 2)), ('T', ('K', 2))]
WRAPPED.update({
    'w_view_t': MW + ET, 'w_view': MW + EQ, 'w_model_of': MW + EQ, 'w_refresh': MW + EQ, 'w_refresh_t': MW + ET,
    'w_lin': [('w', T_('trit', [6, 8])), ('sc', (1, 2**16)), ('bits', ('K', 16))],
    'w_glu': MWC + ET + [('q', T_('int8', [4, 8])), ('a', T_('int64', [4], 0, 2**31 - 1))],
    'w_head_loss': MWC + ET + [('q', T_('int8', [4, 8])), ('a', T_('int64', [4], 0, 2**28)),
                               ('tgt', T_('int64', [4], 0, 4)), ('B', ('K', 2)), ('T', ('K', 2))],
    'w_body': MWC + ET + TOK, 'w_forward': MWC + ET + TOK})
DRAWS = {'w_norm_bwd': 40, 'w_attn_bwd': 40, 'w_body': 4, 'w_forward': 4}


@pytest.mark.parametrize('name', sorted(WRAPPED))
def test_trainer_records(name, tmp_path):
    """the trainer's functions that take records (TLin with ptrit weights, Norm, Ctx, TModel, the builtin model as a
    record), unchanged, called through entries that build the records: equal to the interpreter (value and the
    saturation counter)"""
    src = tmp_path / 'int_tensor_w.tern'
    src.write_text((harness.ROOT / 'examples/int_tensor.tern').read_text() + '\n' +
                   (harness.ROOT / 'tfs/tbuild/trainer_wrap.tern').read_text())
    p = X.compile_tick(src, name, WRAPPED[name], tmp_path / 'out', fn=True)
    X.fn_lockstep(p, _draws(WRAPPED[name], random.Random(name), n=DRAWS.get(name, 12)))


PWRAPPED = {  # int_params.tern's functions that take a PState, through tfs/tbuild/params_wrap.tern's entries
    'w_update': [('r2', ('T', 'int128', [1], 0, 'p72')), ('c', (2**25, 2**32 - 2**25)), ('t', (1, 1000)),
                 ('P', T_('int64', [1, 8], -32512, 32512)), ('G', T_('int64', [1, 8], -(2**31 - 1), 2**31 - 1)),
                 ('l', (0, 2**31 - 1)), ('lrwd', (0, 2**16)), ('nolag', ('K', 1)), ('gmul', ('K', 65536))],
    'w_fixed': [('r2', ('T', 'int128', [1], 0, 'p72')), ('c', (2**25, 2**32 - 2**25)), ('t', (1, 1000)),
                ('P', T_('int64', [1, 8], -(2**31 - 1), 2**31 - 1)), ('G', T_('int64', [1, 8], -(2**31 - 1), 2**31 - 1)),
                ('lr', (0, 32767)), ('nolag', ('K', 1)), ('gmul', ('K', 65536))],
    'w_embed16': [('r2', ('T', 'int128', [1], 0, 'p72')), ('c', (2**25, 2**32 - 2**25)), ('t', (1, 1000)),
                  ('E', T_('int16', [1, 8])), ('e', T_('int64', [1], 1, 2**38)),
                  ('G', T_('int64', [1, 8], -(2**31 - 1), 2**31 - 1)), ('lr', (0, 65536)), ('lrwd', (0, 65536)),
                  ('nolag', ('K', 1)), ('gmul', ('K', 65536))],
    'w_hashes': [('r2', ('T', 'int128', [1], 0, 'p72')), ('c', (0, 2**32 - 2**25)), ('t', (0, 1000))],
    'w_embed8': [('r2', ('T', 'int128', [1], 0, 'p72')), ('c', (2**25, 2**32 - 2**25)), ('t', (1, 1000)),
                 ('E', T_('int8', [1, 8])), ('e', T_('int64', [1], 4, 2**38)),
                 ('G', T_('int64', [1, 8], -(2**31 - 1), 2**31 - 1)), ('lr', (0, 65536)), ('lrwd', (0, 65536)),
                 ('nolag', ('K', 1)), ('gmul', ('K', 65536))],
    'w_embed16m': [('r2', ('T', 'int128', [1], 0, 'p72')), ('c', (2**25, 2**32 - 2**25)), ('t', (1, 1000)),
                   ('E', T_('int16', [1, 8], -32512, 32512)), ('e', T_('int64', [1], 1, 2**38)),
                   ('G', T_('int64', [1, 8], -(2**31 - 1), 2**31 - 1)), ('M', T_('int16', [1, 8], -32767, 32767))],
}


@pytest.mark.parametrize('name', sorted(PWRAPPED))
def test_params_records(name, tmp_path):
    """int_params.tern's rule steps on a state (PState: r2 int128, c, t, seeds), unchanged: equal to the interpreter
    (the state after the step, the new values, the hashes; c from 2^25 on, as after the first step)"""
    src = tmp_path / 'int_params_w.tern'
    src.write_text((harness.ROOT / 'examples/int_params.tern').read_text() + '\n' +
                   (harness.ROOT / 'tfs/tbuild/params_wrap.tern').read_text())
    p = X.compile_tick(src, name, PWRAPPED[name], tmp_path / 'out', fn=True)
    X.fn_lockstep(p, _draws(PWRAPPED[name], random.Random(name), n=12))


HEAP = harness.ROOT / 'tfs' / 'tbuild' / 'prog_heap.tern'
HEAP_CASES = {
    'alias': [('x', T_('int64', [3], -1000, 1000)), ('k', (-50, 50))],
    'branch': [('x', T_('int64', [3], -1000, 1000)), ('y', T_('int64', [3], -1000, 1000)), ('c', (-5, 5))],
    'loops': [('n', (0, 1000))],
    'closures': [('x', T_('int64', [3], -1000, 1000)), ('n', ('K', 4))],
    'globals': [('x', T_('int64', [3], -1000, 1000)), ('k', (-50, 50))],
    'views': [('x', T_('int64', [2, 4], -1000, 1000)), ('k', (-50, 50))],
}


@pytest.mark.parametrize('name', sorted(HEAP_CASES))
def test_heap(name, tmp_path):
    """tern's shared objects as heap cells (a write through any name, element, field or view is seen through all),
    closures sharing their function's variables, while loops inside functions, match, module globals, strings known
    when compiling, int128 constants: equal to the interpreter"""
    p = X.compile_tick(HEAP, name, HEAP_CASES[name], tmp_path, fn=True)
    X.fn_lockstep(p, _draws(HEAP_CASES[name], random.Random(name)))


def test_trit_update_in_place(tmp_path):
    """examples/trit_update.tern's update, twice, on W a packed view of a trits value: it writes W, the
    accumulators st.acc[0], the int128 st.r2[0] and the ints st.s in place; all equal to the interpreter"""
    src = tmp_path / 'tu.tern'
    src.write_text((harness.ROOT / 'examples/trit_update.tern').read_text() + '\n' +
                   (harness.ROOT / 'tfs/tbuild/tu_wrap.tern').read_text())
    params = [('w', T_('trit', [3, 4])), ('G1', T_('int64', [3, 4], -(2**31), 2**31 - 1)),
              ('G2', T_('int64', [3, 4], -(2**31), 2**31 - 1)), ('eta', (0, 2**31 - 1)), ('gamma', (0, 65536)),
              ('seed', ('K', 12345))]
    p = X.compile_tick(src, 'w_tu2', params, tmp_path / 'out', fn=True)
    X.fn_lockstep(p, _draws(params, random.Random('tu2'), n=10))


def test_train_step(tmp_path):
    """the trainer's train() (examples/int_tensor_trainer.tern) as written, one step at a tiny shape: the step
    line, the saved model and every trit-update state equal the interpreter's (tfs/tbuild/train_lockstep.py)"""
    from tfs.tbuild import train_lockstep as TL
    m, hp, tok = TL.setup(tmp_path, steps=1)
    p, regs = TL.compile_train(tmp_path, m, hp, tok)
    o, dom = TL.run_circuit(p, regs)
    assert TL.compare(o, dom, *TL.run_interp(tmp_path)) == []


def test_clock_refused(tmp_path):
    """clock_ns is an opaque input: a compared value that depends on it (here through a branch) is refused, not
    folded; one that only feeds an uncompared timer leaves the comparison alone"""
    p = X.compile_tick(HEAP, 'timed_branch', [('x', (0, 100))], tmp_path / 'a', fn=True)
    with pytest.raises(RuntimeError, match='depend on clock_ns'):
        X.fn_lockstep(p, [{'x': 3}])
    q = X.compile_tick(HEAP, 'timed', [('x', (0, 100))], tmp_path / 'b', fn=True)
    X.fn_lockstep(q, [{'x': 3}, {'x': 50}])


def test_counted_kernel_refused(tmp_path):
    """isat_count is 0 only because every builtin that counts into its counter is refused"""
    src = tmp_path / 'k.tern'
    src.write_text('fn f(x) { return iadd(x, x) }\n')
    with pytest.raises(RuntimeError, match='isat_count'):
        X.compile_tick(src, 'f', [('x', (0, 10))], tmp_path / 'o', fn=True)


@pytest.mark.skipif(not __import__('os').environ.get('TLOWER_SLOW'), reason='~10 min: TLOWER_SLOW=1')
def test_train_tick(tmp_path):
    """train() in the tick form, one step per tick: after every step the model, the trit-update states and the step
    line equal the Python reference's (stepped as many times), and the saves at the end the interpreter's"""
    from tfs.tbuild import train_lockstep as TL
    m, hp, tok = TL.setup(tmp_path, steps=2)
    p, regs = TL.compile_train_tick(tmp_path, m, hp, tok)
    t, bad = TL.tick_lockstep(tmp_path, m, hp, tok, p, regs)
    assert t == 2 and bad == []



@pytest.mark.skipif(not __import__('os').environ.get('TLOWER_SLOW'), reason='~3 min: TLOWER_SLOW=1')
def test_hybrid_step(tmp_path):
    """the integer hybrid's CPU step (examples/hybrid_int_model.tern, through tfs/tbuild/hyb_wrap.tern) at a
    one-layer shape: the whole state after the step equals the interpreter's and tern/intref_hybrid.py's"""
    from tfs.tbuild import hyb_lockstep as HL
    prog = HL.compile_step(tmp_path)
    cases = [HL.case(s) for s in (0, 1)]
    got = [HL.circuit(prog, c[2]) for c in cases]
    assert got == HL.interpreter(prog, [c[2] for c in cases], tmp_path.resolve())
    for (cfg, par, args), g in zip(cases, got):
        assert [HL.flat(w) for w in HL.reference(cfg, par, args)] == g


@pytest.mark.skipif(not __import__('os').environ.get('TLOWER_SLOW'), reason='~5 min: TLOWER_SLOW=1')
def test_hybrid_tick(tmp_path):
    """the hybrid's training loop in the tick form (tfs/tbuild/hyb_wrap.tern htrain: the first step in the prologue,
    one step per tick after it), 3 steps: every tick's model and rule states equal tern/intref_hybrid.py's Trainer
    stepped as many times, the end state the interpreter's and the reference's"""
    from tfs.tbuild import hyb_lockstep as HL
    p = HL.compile_train(tmp_path, 3)
    assert HL.tick_lockstep(p, 0, 3, tmp_path) == (3, [])
