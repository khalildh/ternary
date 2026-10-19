"""MNIST through triadic memories over patch tokens (triadic/gen_mnist.py, README section 60 "MNIST")."""

import numpy as np

from triadic import gen_mnist as gm


def test_patches_round_trip_and_tokens():
    rng = np.random.default_rng(0)
    X = (rng.random((3, 784)) > 0.7).astype(np.uint8)
    P = gm.patches(X)
    assert P.shape == (3, 49, 16) and (gm.unpatch(P) == X).all()
    assert (P[0, 8] == X[0].reshape(28, 28)[4:8, 4:8].ravel()).all()   # token 8: row 1, column 1
    C = np.unique(P.reshape(-1, 16), axis=0).astype(np.float32)       # a codebook holding every patch: exact
    assert (gm.decode(gm.tokenize(P, C), C) == X).all()


def test_memory_reads_counts():
    """written triples read back as p^3 per count on their token, crosstalk under half a count (here from contexts
    sharing their x code: 3 counts x a 0.1 overlap of the y codes)"""
    K = 8
    TC = gm.codes(K, np.random.default_rng(1))
    m = gm.Memory(0)
    xid, yid, tok = np.array([3, 3, 7]), np.array([5, 6, 5]), np.array([2, 4, 1])
    m.write(xid, yid, TC[tok], np.array([1, 3, 2]))
    S = m.read(xid, yid, TC) / gm.p ** 3
    assert np.allclose(S[np.arange(3), tok], [1, 3, 2], atol=0.5)
    S[np.arange(3), tok] = 0
    assert np.abs(S).max() < 0.5
