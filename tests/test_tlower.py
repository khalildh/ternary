"""tlower (tfs/tbuild/tlower.tern): tern programs compiled into one ReGLU tick, run on the C executor with addressed
memory (tfs/reglu_mem.c) in lockstep with the tern interpreter's run of the same source (docs/tern_to_reglu.md)."""
import random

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
