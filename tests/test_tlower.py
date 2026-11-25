"""tlower (tfs/tbuild/tlower.tern): tern programs compiled into one ReGLU tick, run on the C executor with addressed
memory (tfs/reglu_mem.c) in lockstep with the tern interpreter's run of the same source (docs/tern_to_reglu.md)."""
import random

import numpy as np

import pytest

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
                size = int(np.prod(p[2]))
                if k == 0:
                    v = [lo] * size
                elif k == 1:
                    v = [hi] * size
                else:
                    v = [rng.choice([lo, hi, min(max(0, lo), hi), rng.randint(lo, hi),
                                     rng.randint(max(lo, min(-9, hi)), min(hi, max(9, lo)))]) for _ in range(size)]
                a[name] = np.array(v, np.int64).reshape(p[2])
            elif p[0] != 'K':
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
    with pytest.raises(RuntimeError, match='beyond 2\\^62'):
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
