"""tfs/packed_reglu_fast: the incremental executor gives packed_reglu.c's results and errors exactly, on random networks,
at overflow boundaries, after errors, and on full conversations of the committed archives; so do threaded runs."""
import numpy as np
import pytest
from ternary.paths import ROOT
from tfs.flat_reglu import Builder, Network
from tfs.packed_reglu import PackedNetwork, pack
from tfs.packed_reglu_fast import IncrementalPackedNetwork, run_parallel
from tfs.recurrent_actor import Run
from tfs.lower_arithmetic import compare_runs
from tfs import actor_mid_data as D

ARTIFACTS = ROOT / 'examples/weights/recurrent_reglu'
from tfs.reglu_weights import ensure as _ensure_weights   # the archives live on Hugging Face
try:
    _ensure_weights(ARTIFACTS)
except RuntimeError as _e:
    pytest.skip(f"the ReGLU weights are not available: {_e}", allow_module_level=True)


def random_network(seed, n_in=17, layers=4, width=23):
    """A layered random ReGLU net: each layer's gates read the inputs and every earlier layer."""
    rng = np.random.default_rng(seed)
    b = Builder()
    x = b.allocate(n_in)
    wires = np.asarray(x)
    outs = []
    for _ in range(layers):
        k = rng.integers(1, 4)
        y = b.gate(wires[rng.integers(0, len(wires), (width, k))], rng.choice([-1, 1], (width, k)),
                   wires[rng.integers(0, len(wires), (width, 2))], rng.choice([-1, 1], (width, 2)))
        outs.append(np.asarray(y))
        wires = np.r_[wires, y]
    p = b.finish(x, np.r_[x, np.concatenate(outs)])
    layout = {'x': dict(start=0, stop=n_in, shape=[n_in], dtype='int64')}
    ny = n_in + layers * width
    obs = {'y': dict(start=n_in, stop=ny, shape=[ny - n_in], dtype='int64')}
    return Network(p, {'x': np.zeros(n_in, np.int64)}, layout, obs, {})


def outcome(net, x):
    try:
        return ('value', net.step(x).tolist())
    except ArithmeticError as e:
        return ('error', str(e))


@pytest.mark.parametrize('seed', range(4))
def test_random_sequences(seed):
    """Sequences of inputs that change a few positions at a time (as microticks do), with overflows mixed in: the
    incremental executor gives every result and error the full one gives, and recovers after an error."""
    rng = np.random.default_rng(100 + seed)
    data = pack(random_network(seed))
    full, inc = PackedNetwork(data), IncrementalPackedNetwork(data)
    x = rng.integers(-50, 50, 17, dtype=np.int64)
    errors = partial = 0
    for t in range(300):
        y = x.copy()
        for i in rng.choice(17, rng.integers(0, 4), replace=False):
            y[i] = rng.choice([rng.integers(-50, 50), 2 ** 62, -2 ** 62, 2 ** 31]) if rng.random() < 0.1 else \
                rng.integers(-50, 50)
        a, b = outcome(full, y), outcome(inc, y)
        assert a == b, t
        errors += a[0] == 'error'
        partial += a[0] == 'value' and 0 < inc.evaluated < len(data['ow'])
        x = y
    assert errors and partial  # both paths exercised


@pytest.mark.parametrize('mode', ['inline', 'token'])
def test_full_conversation_incremental(mode):
    """Every microtick of a full conversation, both interventions: all state and observer values equal."""
    p = PackedNetwork.load(ARTIFACTS / (mode + '.npz'))
    q = IncrementalPackedNetwork(p.packed)
    for delta in (0, 1):
        a, b = Run(p), Run(q)
        for r in (a, b):
            r.state['intervention_delta'][:] = delta
            r.run(D.prompt(('chain', 2, 3, 0, 4)), 80)
        compare_runs(a, b)
        assert b.public_answer() == [D.encoded(9 + delta, 0)]
    assert 0 < q.evaluated < len(p.packed['ow'])


def test_full_conversations_parallel():
    """Seven held-out cases on three threads against one Run each."""
    p = PackedNetwork.load(ARTIFACTS / 'inline.npz')
    _, catalog = D.cases()
    cases = [cs[-1] for cs in catalog.values()]
    runs = run_parallel(p, [D.prompt(c) for c in cases], p.meta['capacity'], threads=3)
    for c, b in zip(cases, runs):
        a = Run(p)
        a.run(D.prompt(c), p.meta['capacity'])
        compare_runs(a, b)
    # (as on every backend: the six in-range cases right, the out-of-range one not; docs/tfs_packed_reglu_gpu_toy.md)
    assert sum(b.public_answer() == D.teacher(c, 'inline')[3] for c, b in zip(cases, runs)) == 6


def test_fault_and_budget_match():
    p = PackedNetwork.load(ARTIFACTS / 'inline.npz')
    q = IncrementalPackedNetwork(p.packed)
    case = ('chain', 2, 3, 0, 4)
    for limit in (0, 17):
        prompt = [] if not limit else D.prompt(case)
        a, b = Run(p), Run(q)
        a.run(prompt, limit)
        b.run(prompt, limit)
        compare_runs(a, b)
    a, b = Run(p), Run(q)
    for r in (a, b):
        r.state['intervention_delta'][:] = 100
        with pytest.raises(ValueError):
            r.run(D.prompt(case), 80)
    compare_runs(a, b)
