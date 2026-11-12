"""tfs/reglu_lens.py: provenance leaves the program unchanged, attributions sum exactly, patch + replay equals a
fresh run with the patched input. Small synthetic recurrent programs; the trained-circuit checks skip without the
archives (python -m tfs.reglu_weights) or the provenance sidecar (python -m tfs.reglu_lens provenance)."""
import json
from pathlib import Path
import numpy as np
import pytest
from tfs import reglu_lens as RL
from tfs.flat_reglu import Network
from tfs.lower_reglu import lower
from tfs.packed_reglu import pack
from tfs.tensor_recurrence import Graph


def toy_graph():
    """A small recurrent graph: a counter, a matrix-vector product, a clipped and shifted accumulator."""
    g = Graph()
    s = g.state('s', np.zeros(1, np.int64))
    acc = g.state('acc', np.zeros(3, np.int32))
    w = g.state('w', np.array([[3, -2, 5], [1, 4, -7], [-6, 2, 1]], np.int64))
    x = g.op('add', s, g.const(np.array([1])))
    v = g.op('matmul', w, g.op('mul', g.op('cast', acc, dtype='int64'), x))
    y = g.op('clip', g.op('add', g.op('rshr', v, shift=2), g.op('maximum', x, g.const(np.array([2])))), limit=1000)
    g.outputs = {'s': x, 'acc': g.op('cast', g.op('add', y, g.op('sign', v)), dtype='int32'), 'w': w}
    g.observers = {'v': v, 'y': y}
    return g


@pytest.fixture(scope='module')
def toy():
    g = toy_graph()
    prov = {}
    n = lower(g, None, provenance=prov)
    return g, n, prov


def test_provenance_leaves_program_unchanged(toy):
    g, with_prov, prov = toy
    plain = lower(g, None)
    assert RL.program_digest(plain.program) == RL.program_digest(with_prov.program)
    # every gate lies in exactly one source node's span
    spans = prov['spans']
    old = prov['retained'][with_prov.program['ow']]
    inside = (spans[:, :1] <= old[None]) & (old[None] < spans[:, 1:])
    assert np.all(inside.sum(axis=0) == 1)


def test_trained_provenance_matches_manifest():
    path = RL.OUT / 'inline' / 'nodes.json'
    if not path.exists():
        pytest.skip('no provenance sidecar (python -m tfs.reglu_lens provenance)')
    summary = json.loads(path.read_text())['summary']
    manifest = json.loads((RL.WEIGHTS / 'manifest.json').read_text())
    assert summary['program_sha256'] == manifest['artifacts']['inline']['program_sha256']
    assert summary['gates'] == manifest['artifacts']['inline']['scalar_gates'] == summary['gates_labeled']


def lens(n):
    return RL.LensNetwork(pack(n))


def test_lens_equals_packed_and_attribution_sums(toy):
    g, n, _ = toy
    net = lens(n)
    rng = np.random.default_rng(5)
    for _ in range(12):
        state = dict(s=rng.integers(-50, 50, 1), acc=rng.integers(-300, 300, 3).astype(np.int32),
                     w=rng.integers(-9, 9, (3, 3)))
        expected, eo = g(state)
        bank = net.evaluate(net.flat(state))
        outs = bank[net._yw]
        got = net.typed(outs[:net.nf])
        for k in expected:
            assert np.array_equal(np.asarray(expected[k]).astype(got[k].dtype).reshape(got[k].shape), got[k]), k
        for w in net._yw:
            r = RL.attribute(net, int(w))
            assert sum(k * v for k, v in r['leaves'].values()) == r['value'] == int(bank[w])
        # a cut: stop at the matmul's inputs' producers is still exact
        stop = set(int(x) for x in net.packed['fw'])
        r = RL.attribute(net, int(net._yw[-1]), stop=stop)
        assert sum(k * v for k, v in r['leaves'].values()) == r['value']


def test_patch_replay_equals_fresh_patched_input(toy):
    _, n, _ = toy
    net = lens(n)
    start = net.flat(dict(s=np.array([0]), acc=np.array([1, -2, 3], np.int32), w=np.array([[3, -2, 5], [1, 4, -7], [-6, 2, 1]])))
    base = RL.feedback(net, start.copy(), 1, 10)
    # A patch on a gate wire at tick 4, replayed from the recorded input of tick 4 ...
    gate = int(net.packed['ow'][len(net.packed['ow']) // 2])
    patched = RL.feedback(net, start.copy(), 1, 10, patches={4: [(gate, 7)]})
    replayed = RL.feedback(net, base[2].copy(), 4, 7, patches={4: [(gate, 7)]})
    assert all(np.array_equal(a, b) for a, b in zip(patched[3:], replayed))
    assert all(np.array_equal(a, b) for a, b in zip(patched[:3], base[:3]))
    # ... and a patch on an input (state) wire equals a fresh run whose state was edited before that tick.
    i = net.nf - 2
    wire = int(net.packed['fw'][i])
    a = RL.feedback(net, start.copy(), 1, 10, patches={6: [(wire, 42)]})
    edited = base[4].copy()
    edited[i] = 42
    b = base[:5] + RL.feedback(net, edited, 6, 5)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not all(np.array_equal(x, y) for x, y in zip(a, base))


@pytest.fixture(scope='module')
def trained():
    path = RL.WEIGHTS / 'inline.npz'
    if not path.exists():
        pytest.skip('no trained archive (python -m tfs.reglu_weights)')
    return RL.LensNetwork.load(path)


def test_trained_run_replay_and_attribution(trained):
    from tfs import actor_mid_data as D
    from tfs.packed_reglu import PackedNetwork
    from tfs.recurrent_actor import Run
    net = trained
    prompt = D.prompt(['leaf', 2, 3, 0])
    ref = Run(PackedNetwork(net.packed))
    ref.run(prompt, 8)
    r = RL.fresh(net, prompt, limit=8)
    assert RL.state_equal(r, ref) and r.records == ref.records
    # replay from a recorded tick, with a patch, equals a fresh run with the same patch
    tick = 20
    gate = int(net.output_wires('x', (0, 3)))
    patches = {tick: [(gate, 12345)]}
    f = RL.fresh(net, prompt, patches=patches, limit=8)
    p = RL.replay(net, r.flat_at(tick), tick, patches=patches)
    assert RL.state_equal(f, p) and f.ticks == p.ticks
    assert not RL.state_equal(f, r)
    # the logit accumulator of the last finish decomposes exactly
    finish = max(RL.finish_ticks(r).values())
    r.bank_at(finish)
    out = net.output_wires('logits')
    a = RL.attribute(net, int(out[int(np.argmax(net.bank[out]))]))
    assert sum(k * v for k, v in a['leaves'].values()) == a['value']
