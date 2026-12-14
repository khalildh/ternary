import numpy as np
import pytest

from scripts.research.field_cpu.world import fit, predict


def test_unseen_transitions_and_permuted_actions():
    states = np.arange(31)
    outcomes = np.stack([np.minimum(states, 13), np.maximum(5, states), states+8,
                         states*3, states-6], axis=1)
    outcomes[(outcomes < 0) | (outcomes > 30)] = -1
    x = states[::2]
    weights = fit(x, outcomes[x])
    assert np.array_equal(predict(weights), outcomes)
    assert np.array_equal(fit(x, outcomes[x, ::-1]), weights[::-1])


def test_invalid_and_unknown():
    with pytest.raises(ValueError):
        fit(np.array([0, 0]), np.zeros((2, 1), dtype=int))
    with pytest.raises(ValueError):
        fit(np.array([0]), np.array([[31]]))
    assert np.all(predict(fit(np.array([0]), np.array([[-1]]))) == -1)
