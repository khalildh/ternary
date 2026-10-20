"""Sparse patches (edit/core.py sparse_solve): the column-restricted write is the least-squares optimum on its
columns (all columns: the dense write), row restriction keeps the dense rows, magnitude pruning keeps the fraction."""

import numpy as np
import pytest

from edit import core


@pytest.fixture
def problem():
    rng = np.random.default_rng(0)
    F2, D, n = 49, 12, 5
    K = np.abs(rng.normal(0, 1, (n, F2))) * (rng.random((n, F2)) < 0.4)
    R = rng.normal(0, 1, (n, D))
    X = rng.normal(0, 1, (200, F2))
    S = X.T @ X / 200
    A = K.T @ K + 0.1 * S
    return K, R, A, S


def test_dense_equals_all_columns(problem):
    K, R, A, S = problem
    dense = np.linalg.solve(A, K.T @ R).T
    assert np.allclose(core.sparse_solve(K, R, A, S, {"cols": K.shape[1]}), dense)


def test_columns_are_restricted_optimum(problem):
    K, R, A, S = problem
    dC = core.sparse_solve(K, R, A, S, core.parse_sparse("cols:10"))
    J = np.nonzero(np.abs(dC).sum(0))[0]
    assert len(J) <= 10

    def obj(W):
        return np.sum((K @ W.T - R) ** 2) + 0.1 * np.trace(W @ S @ W.T)
    base = obj(dC)
    rng = np.random.default_rng(1)
    for _ in range(20):                           # any perturbation on the same columns is worse
        P = np.zeros_like(dC)
        P[:, J] = rng.normal(0, 1e-3, (dC.shape[0], len(J)))
        assert obj(dC + P) >= base - 1e-12
    assert len(np.nonzero(np.abs(core.sparse_solve(K, R, A, S, {"scols": 7})).sum(0))[0]) <= 7


def test_rows_and_magnitude(problem):
    K, R, A, S = problem
    dense = np.linalg.solve(A, K.T @ R).T
    r = core.sparse_solve(K, R, A, S, core.parse_sparse("rows:4"))
    kept = np.nonzero(np.abs(r).sum(1))[0]
    assert len(kept) == 4 and np.allclose(r[kept], dense[kept])
    m = core.sparse_solve(K, R, A, S, core.parse_sparse("mag:0.1"))
    assert abs((m != 0).mean() - 0.1) < 0.01 and np.allclose(m[m != 0], dense[m != 0])
    with pytest.raises(ValueError):
        core.parse_sparse("top:3")
