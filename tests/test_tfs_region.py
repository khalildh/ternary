import numpy as np
import pytest

from tern import intref_hybrid_decode as HD
from tfs import region_data as D
from tfs.region import Clock, Nets, export
from tfs.region_checks import check
from tests.test_hybrid_decode import make_ckpt


@pytest.fixture(scope='module')
def fixture(tmp_path_factory):
    p = tmp_path_factory.mktemp('region')
    nets = Nets(export(p / 'nets'))
    cfg, params = HD.load_params(make_ckpt(p, [D.V, 32, 3, 2, 4, 4, 1, 128]))
    return cfg, params, nets


def test_isolation_replay_negative_controls(fixture):
    assert check(*fixture)['replay_identical']


def test_compiled_mask_and_ternary_coefficients(fixture):
    _, _, nets = fixture
    rng = np.random.default_rng(901)
    q, k, p, j = rng.integers(0, 500, (4, 2000))
    k[:1000] = q[:1000]
    assert np.array_equal(nets.keep(q, k, p, j), (q == k) & (j <= p))
    for net in (nets.control.net, nets.permission.net):
        assert not net.heads
        assert set(net.op_l[2]) <= {-1, 1}
        assert set(net.op_g[2]) <= {-1, 1}


def test_bad_readout_and_empty_request(fixture):
    c = Clock(*fixture)
    c.feed([D.BOS, D.ASK, D.GO])
    assert c.readout() == D.ERROR
    with pytest.raises(ValueError, match='readout'):
        c.append(D.IDS['red'])
    c.drain()
    assert c.state['owner'] == 0 and c.state['serial'] == 0


def test_attention_hook_rejects_invalid_views(fixture):
    cfg, params, _ = fixture
    for view in (lambda p, n: (np.arange(n), np.zeros((n, n), bool)),
                 lambda p, n: (np.arange(n), np.ones((n, n), bool)),
                 lambda p, n: (np.full(n, -1), np.eye(n, dtype=bool))):
        d = HD.Decoder(cfg, params, tmax=128)
        d.attention_view = view
        with pytest.raises(ValueError, match='view'):
            d.prefill(np.array([D.BOS, D.QEND]).reshape(-1, 1))


def test_data_row_boundaries(tmp_path):
    manifest = D.build(tmp_path)
    from tfs import data
    tokens = data.read_tokens(tmp_path / 'train.bin')
    starts = np.load(tmp_path / 'train.starts.npy')
    mask = np.fromfile(tmp_path / 'train.mask.bin', np.uint8)
    assert manifest['stats']['train']['max_document_tokens'] <= 32
    for start in starts:
        row = tokens[start:start+33]
        assert row[0] == D.BOS and row[-1] == D.PAD
        assert not mask[start:start+33][row == D.PAD].any()
