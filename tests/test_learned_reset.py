import numpy as np
from triadic.learned_reset import LearnedResetTrainer, dataset
from triadic.step_loops import H, integer_matmuls, state_hash


def test_only_node_targets_and_shape_does_not_change_answers():
    node, obs, targets, color, shape = dataset(0)
    assert targets.shape == (8, 32) and targets.min() >= 0 and targets.max() < 8
    np.testing.assert_array_equal(targets[:, ::2], targets[:, 1::2])
    assert np.any(obs[::2] != obs[1::2])
    # Delayed forks: colors share the prefix and require opposite decisions later.
    np.testing.assert_array_equal(targets[:2, 0], targets[:2, 2])
    assert targets[-1, 0] != targets[-1, 2]


def test_reset_has_exactly_one_bit_beyond_own_predicted_node():
    tr = LearnedResetTrainer(0, steps=20)
    node, obs, targets, _, _ = dataset(0)
    with integer_matmuls():
        f = tr.forward_trace(node, targets, obs)
        code = tr.codes[0]['values'].copy()
        assert set(code.tolist()) <= {-1, 1}
        chosen = f['heads'][1]['logits'].argmax(-1)
        base = H.embed(tr.W8('E'), tr.e('E'), chosen)
        q, a = H.quant(code[:, None] << 16)
        w, e = tr.decoder()
        expected = H.satc(base+H.lin(q, a, w, e, 16, H.I32MAX))
        np.testing.assert_array_equal(f['layers'][2]['x'], expected)
        logits = np.stack([h['logits'] for h in f['heads']])
        g = tr.forward_trace(node, np.zeros_like(targets), obs)
        np.testing.assert_array_equal(logits, np.stack([h['logits'] for h in g['heads']]))
        tr.mode = 'node'
        f = tr.forward_trace(node, targets, obs)
        tr.mode, tr.intervention = 'learned', 'zero'
        g = tr.forward_trace(node, targets, obs)
        np.testing.assert_array_equal(np.stack([h['logits'] for h in f['heads']]),
                                      np.stack([h['logits'] for h in g['heads']]))
    assert not tr.W8('0.qkv').any() and not tr.W8('0.o').any()
    assert tr.cfg.T == 1 and tr.cfg.V == 8


def test_later_node_loss_trains_reset_without_code_labels():
    node, obs, targets, _, _ = dataset(1)
    targets = targets.copy()
    targets[:2] = -1  # no loss before the first reset
    with integer_matmuls():
        for mode in ('learned', 'node'):
            tr = LearnedResetTrainer(1, steps=20, mode=mode)
            before = state_hash(tr)
            tr.train_trace(node, targets, obs)
            assert state_hash(tr) != before
            if mode == 'learned':
                assert tr.reset_ge.any() and tr.reset_gd.any()
            else:
                assert not tr.reset_ge.any() and not tr.reset_gd.any()
