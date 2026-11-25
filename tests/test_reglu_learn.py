"""The ReGLU training circuit (tfs/reglu_learn.py, docs/reglu_learn.md): one integer training step of one BitLinear
layer as one recurrent ReGLU program, bit-exact against the Python spec (the intref functions composed) and the tern
trainer's ops (examples/reglu_learn_ref.tern), after every step."""
import platform

import numpy as np
import pytest

from tfs import reglu_learn as L


def compare(net, cfg, W0, batches):
    spec = L.run_spec(cfg, W0, batches)
    states, outs = L.run_circuit(net, cfg, W0, batches)
    for i, sp in enumerate(spec):
        cs = L.circuit_state(net, states[i + 1])
        for key, v in sp['state'].items():
            assert np.array_equal(np.asarray(v), np.asarray(cs[key])), (i, key)
        for name in ('logits', 'dlogits', 'G', 'qw', 'qe'):
            assert np.array_equal(L.read(net, outs[i], name), sp[name]), (i, name)
        assert np.array_equal(L.read(net, outs[i], 'dx'), sp['dx']), i
        assert int(L.read(net, outs[i], 'step_flips')[0]) == sp['flips']
    return spec, states


@pytest.fixture(scope='module')
def small():
    cfg = L.Config(m=4, n=6, T=3)
    return cfg, L.build(cfg)


def test_matches_spec_several_seeds(small):
    cfg, net = small
    for seed in range(3):
        W0, batches = L.make_task(cfg, seed, 5)
        spec, _ = compare(net, cfg, W0, batches)
        assert np.any(spec[-1]['state']['acc'] != 0)   # the accumulators moved


def test_flips_and_large_pressure():
    cfg = L.Config(m=4, n=6, T=3, eta=1 << 22)
    net = L.build(cfg)
    W0, batches = L.make_task(cfg, 5, 4)
    spec, _ = compare(net, cfg, W0, batches)
    assert sum(s['flips'] for s in spec) > 10           # trits move, saturate, accumulators clip


def test_edge_cases(small):
    cfg, net = small
    W0, b = L.make_task(cfg, 8, 4)
    b[0] = (b[0][0], np.zeros(3, np.int64), b[0][2])                    # a = 0: G = 0, rms = 0 (K = S = 0)
    b[2] = (np.zeros((3, 6), np.int64), b[2][1], b[2][2])               # q = 0: equal logits
    b[3] = (np.full((3, 6), -127), np.full(3, cfg.a_max - 1), b[3][2])  # the input domain's extremes
    spec, _ = compare(net, cfg, W0, b)
    assert spec[0]['state']['K'] == 0 and spec[0]['state']['rms'] == 0


def test_other_hyperparameters():
    for cfg in (L.Config(m=3, n=4, T=2, eta=1, gamma=0), L.Config(m=3, n=4, T=2, eta=1 << 30, gamma=65536),
                L.Config(m=5, n=3, T=2, scale=1 << 20, a_max=1 << 24, seed=12345)):
        net = L.build(cfg)
        W0, batches = L.make_task(cfg, 3, 3)
        compare(net, cfg, W0, batches)


def test_one_gate_kind_and_domain(small):
    cfg, net = small
    p = net.program
    assert set(np.unique(p['lc'])) <= {-1, 1} and set(np.unique(p['gc'])) <= {-1, 1}
    assert net.meta['format'] == 'reglu-learn-v1'
    k = L.gate_kinds(net)
    assert k['total'] == len(p['ow']) == sum(k[x] for x in ('affine', 'relu', 'constant_product', 'product'))
    with pytest.raises(ValueError):
        L.check_batch(cfg, np.zeros((3, 6)), np.full(3, cfg.a_max), np.zeros(3))


def test_packed_and_raw_feedback(small):
    """The packed executor (the one the per-tick prover is checked against) gives the same next states."""
    from tfs.packed_reglu import PackedNetwork, pack
    cfg, net = small
    packed = PackedNetwork(pack(net))
    W0, batches = L.make_task(cfg, 1, 3)
    states, _ = L.run_circuit(net, cfg, W0, batches)
    for s in range(3):
        assert np.array_equal(packed.step(states[s])[:len(states[s])], net.step(states[s])[:len(states[s])])


@pytest.mark.parametrize('compiled', [False, True])
def test_tern_trainer(tmp_path, compiled):
    if compiled and not (platform.system() == 'Darwin' and platform.machine() == 'arm64'):
        pytest.skip('compiled tern needs macOS arm64')
    cfg = L.Config(m=4, n=6, T=3, eta=1 << 21)
    W0, batches = L.make_task(cfg, 2, 4)
    L.write_tern_inputs(tmp_path, cfg, W0, batches)
    tern = L.run_tern(tmp_path, compiled=compiled)
    spec = L.run_spec(cfg, W0, batches)
    assert sum(s['flips'] for s in spec) > 0
    for a, b in zip(spec, tern):
        for key, v in a['state'].items():
            assert np.array_equal(np.asarray(v), np.asarray(b['state'][key])), key
        for key in ('dx', 'dlogits', 'G'):
            assert np.array_equal(a[key], b[key]), key


def test_trace_of_a_flip():
    """The wire bank of the program agrees with the executor, and the weight's pressure is the sum of its examples'
    terms (tfs/reglu_learn_trace.py)."""
    from tfs.reglu_learn_trace import trace
    r = trace(d=4, T=4, steps=12, seed=0)
    assert r['wire_bank_checked'] and r['W_after'] != r['W_before']
    assert sum(r['terms']) == r['G'] and abs(r['u']) > r['threshold']
    assert all(e['flips_without'] == (e['example'] not in r['necessary']) for e in r['examples'])


def test_stark_export(tmp_path):
    """The program in the per-tick prover's format, and one states file per tick whose second row is the raw output."""
    from tfs.reglu_learn_eval import export
    info = export(4, 2, 2, tmp_path / 'p')
    assert (tmp_path / 'p.rprog').stat().st_size > 0 and len(info['states']) == 2
    raw = np.fromfile(info['states'][0], dtype='<i8', offset=24).reshape(2, -1)
    assert raw.shape[1] == info['state_values']
