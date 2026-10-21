"""phase0/next_groups.py's pieces that need no model: the alignment of two tokenizations (which old position is the
context just before each new token) and the balanced spherical k-means (exact group sizes)."""

import numpy as np

from phase0 import next_groups as NG


def test_targets_of():
    # text "ab cd" + EOT: old tokens "ab", " cd", EOT; new tokens "a", "b", " c", "d", EOT (lengths by id)
    old_len = np.array([5, 2, 3])            # 0 = EOT (5 bytes), 1 = "ab", 2 = " cd"
    new_len = np.array([5, 1, 1, 2, 1])      # 0 = EOT, 1 = "a", 2 = "b", 3 = " c", 4 = "d"
    old = np.array([1, 2, 0, 1])
    new = np.array([1, 2, 3, 4, 0, 1, 2])
    tgt, share = NG.targets_of(old, new, old_len, new_len)
    # after "ab" comes " c" (aligned); after " cd" comes EOT; after EOT comes "a"; "b" and "d" start inside old tokens
    assert tgt.tolist() == [3, 0, 1, -1]
    assert abs(share - 3 / 7) < 1e-12        # " c", EOT, the second "a" (the first token has no context)


def test_balanced_kmeans_sizes():
    rng = np.random.default_rng(0)
    centres = NG.unit(rng.standard_normal((9, 16)))
    X = NG.unit(centres[rng.integers(0, 9, 900)] + 0.3 * rng.standard_normal((900, 16)))
    cap = np.full(9, 100)
    cap[0], cap[1] = 90, 110
    asg, hist = NG.balanced_kmeans(X.astype(np.float32), 9, cap, 20, rng, lambda s: None)
    assert np.bincount(asg, minlength=9).tolist() == cap.tolist()
    assert hist[-1] > 0.6 and hist[-1] >= hist[0] - 1e-6


def test_balanced_assign_prefers_best():
    sc = np.array([[0.9, 0.1], [0.8, 0.7], [0.2, 0.3], [0.95, 0.0]])
    asg = NG.balanced_assign(sc, np.array([2, 2]))
    assert asg.tolist() == [0, 1, 1, 0]     # group 0 takes its best two proposers (rows 3, 0)
