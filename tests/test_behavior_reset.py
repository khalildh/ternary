import numpy as np
import pytest
from triadic import behavior_reset as BR
from triadic.step_loops import H, integer_matmuls


def test_integer_encoder_selects_relevant_feature_over_distractor():
    x = np.array([[c, s, 1] for c in (-127, 127) for s in (-127, 127)], np.int64)
    y = np.array([-1, -1, 1, 1], np.int64)
    with integer_matmuls():
        w, history = BR.fit_perceptron(x, y, 0)
    assert w.dtype == np.int64 and history[-1]['wrong'] == 0
    np.testing.assert_array_equal(np.where(x@w >= 0, 1, -1), y)


def test_runtime_codec_uses_only_current_state_not_future_rollouts(monkeypatch):
    tr = BR.CodecTrainer(0, mode='internal')
    tr.st['0.C'].P[:] = 0
    prototypes = np.zeros((8, 2, 16), np.int64)
    for n in range(8):
        prototypes[n, :, n] = 65536
        prototypes[n, :, 8] = [-8192, 8192]
    weights = np.zeros(17, np.int64); weights[8] = 1
    tr.codec = dict(prototypes=prototypes, weights=weights, quadratic=False)
    tr.codec_interval, tr.codec_intervention = 2, None
    node = np.repeat(np.arange(8), 4)
    obs = np.zeros((32, 16), np.int64)
    obs[:, 8] = np.tile([-8192, -8192, 8192, 8192], 8)
    obs[:, 9] = np.tile([-8192, 8192, -8192, 8192], 8)
    monkeypatch.setattr(BR, 'rollout', lambda *a, **k: (_ for _ in ()).throw(AssertionError('future oracle')))
    with integer_matmuls():
        f = tr.forward_trace(node, np.zeros((8, 32), np.int64), obs)
        np.testing.assert_array_equal(f['layers'][2]['x'], prototypes[node, (obs[:, 8] > 0).astype(np.int64)])
        # Distinct nuisance inputs with the same node/code become exactly equal.
        np.testing.assert_array_equal(f['layers'][2]['x'][::2], f['layers'][2]['x'][1::2])
        np.testing.assert_array_equal(tr.codec['prototypes'], prototypes)
        np.testing.assert_array_equal(tr.codec['weights'], weights)
        with pytest.raises(ValueError):
            tr.train_trace(node, np.zeros((8, 32), np.int64), obs)
