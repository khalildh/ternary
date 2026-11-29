import numpy as np
import pytest
from triadic.marker_memory import MarkerTrainer, trajectory, predict, MODES
from triadic.step_loops import integer_matmuls, state_hash


def test_marker_is_needed_after_routes_merge():
    y = trajectory(np.array([3*3+1, 3*3+2]))//3
    np.testing.assert_array_equal(y[:2, 0], y[:2, 1])
    np.testing.assert_array_equal(y[:3], [[4, 4], [5, 5], [6, 7]])
    delayed = trajectory(np.array([1, 2]))//3
    np.testing.assert_array_equal(delayed[:5, 0], delayed[:5, 1])
    np.testing.assert_array_equal(delayed[5], [6, 7])


def test_resets_discard_only_requested_information_and_use_no_targets():
    tr = MarkerTrainer(0, steps=10)
    # Identity recurrence makes the reset representation directly inspectable.
    tr.st['0.C'].P[:] = 0
    tokens = np.arange(24)
    with integer_matmuls():
        for richer in (False, True):
            tr.reset_interval, tr.richer_reset = 1, richer
            f = tr.forward_trace(tokens, trajectory(tokens))
            after = f['layers'][1]['x']
            if richer:
                assert not np.array_equal(after[10], after[11])
            else:
                np.testing.assert_array_equal(after[10], after[11])
                assert not after[:, 8:10].any()
        tr.reset_interval = 0
        before = state_hash(tr)
        for mode in MODES:
            _, a = predict(tr, tokens, mode)
            _, b = predict(tr, tokens, mode, np.full((8, 24), 23, np.int64))
            np.testing.assert_array_equal(a, b)
        assert state_hash(tr) == before
        tr.reset_interval = 1
        with pytest.raises(ValueError):
            tr.train_trace(tokens, trajectory(tokens))
    assert tr.cfg.T == 1
    assert not tr.W8('0.qkv').any() and not tr.W8('0.o').any()
