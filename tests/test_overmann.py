"""The Overmann experiments (overmann/, docs/overmann_experiments.md): the hetero-associative TAM port (exact recall
below capacity, an empty read for unknown keys and for ties, his default threshold), FlyHash, the unique gate, and the
LM's sliding-window log-probs."""

import numpy as np
import pytest

from overmann.tam import TAM, FlyHash, default_threshold, random_sets


def test_threshold_matches_his_table():
    # "Creating Intelligence" p. 52: N 1000, P 10 -> T 7 (auto-associative); our hetero default for the same sizes
    assert default_threshold(1000, 10, 1000, 10) == 7
    assert default_threshold(1000, 7, 1000, 7) == 6


def test_recall_noise_and_unknown():
    rng = np.random.default_rng(0)
    m = TAM(300, 12, 200, 8)
    A, B = random_sets(2000, 300, 12, rng), random_sets(2000, 200, 8, rng)
    for a, b in zip(A, B):
        m.write(a, b)
    for a, b in zip(A[:50], B[:50]):
        assert np.array_equal(m.read(a), b)                       # exact recall
        x = a.copy()
        x[:2] = rng.choice(np.setdiff1d(np.arange(300), a), 2, replace=False)
        assert np.array_equal(m.read(x), b)                       # two of twelve elements replaced
    unknown = random_sets(50, 300, 12, rng)
    assert sum(len(m.read(u)) for u in unknown) == 0              # unknown keys read empty


def test_tie_reads_empty_and_subsampling_breaks_it():
    rng = np.random.default_rng(1)
    m = TAM(500, 10, 500, 10)
    (a1, a2), (b1, b2) = random_sets(2, 500, 10, rng), random_sets(2, 500, 10, rng)
    m.write(a1, b1)
    m.write(a2, b2)
    both = np.union1d(a1, a2)
    assert len(m.read(both)) == 0                                  # p. 29: a union of two equal patterns ties
    assert np.array_equal(m.read(both[both != a1[0]]), b2)         # one element less: a unique best match


def test_flyhash():
    rng = np.random.default_rng(2)
    H = rng.normal(size=(200, 16)).astype(np.float32)
    f = FlyHash(16, 400, 12, seed=3).fit(H)
    k = f(H[:5])
    assert k.shape == (5, 12) and np.array_equal(k, f(H[:5])) and (np.diff(k, axis=1) > 0).all()
    assert len(np.intersect1d(f(H[0])[0], f(H[0] + 1e-4)[0])) == 12     # nearby inputs: the same code
    assert len(np.intersect1d(k[0], k[1])) < 8                            # unrelated inputs: little overlap


def test_unique_gate():
    from trimem.context import Prediction
    from overmann.gate import Unique
    g = Unique(0.5, 3)
    lp = np.log(np.full(4, 0.25))
    assert g(Prediction(3, [1], [2]), lp) == 0.5
    assert g(Prediction(3, [1, 2], [2, 1]), lp) == 0.0            # ambiguous: no answer
    assert g(Prediction(2, [1], [1]), lp) == 0.0                  # below min_order
    assert g(Prediction(), lp) == 0.0


def test_sliding_window_logprobs():
    torch = pytest.importorskip("torch")
    from overmann import lm
    torch.manual_seed(0)
    m = lm.LM(V=50, D=32, L=2, H=2, dk=4, T=16).eval()
    ids = np.random.default_rng(0).integers(0, 50, 40)
    lp = lm.logprobs(m, ids, window=16, stride=8)
    with torch.no_grad():
        full = torch.log_softmax(m(torch.as_tensor(ids[:16])[None])[0], -1).numpy()
        tail = torch.log_softmax(m(torch.as_tensor(ids[24:40])[None])[0], -1).numpy()
    assert np.allclose(lp[:16], full, atol=1e-5)                   # inside the window: the plain forward
    assert np.allclose(lp[32:40], tail[8:], atol=1e-5)             # past it: positions see the last 8-16 tokens
